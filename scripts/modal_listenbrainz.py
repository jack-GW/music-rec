"""ListenBrainz listening history -> collaborative-filtering tables (user x track, user x album), on Modal CPUs.

Source (CC0): the "spark" full export, published twice a month next to the JSON listens dump:
  https://data.metabrainz.org/pub/musicbrainz/listenbrainz/fullexport/listenbrainz-dump-<id>-<date>-<time>-full/
      listenbrainz-spark-dump-<id>-<date>-<time>-full.tar
It is an UNCOMPRESSED tar (263 GB in Nov 2026) of ~1,570 zstd parquet files (<=200 MB, ~2.2M listens each, oldest
first), one row per listen: listened_at, created, user_id (integer, no user name), recording_msid, artist_name, artist_credit_id,
release_name, release_mbid, recording_name, recording_mbid, artist_credit_mbids. Names are the MusicBrainz-mapped
ones where the listen was mapped, the submitted ones otherwise. There is no release-group MBID in the dump.

Because the tar is uncompressed and the server honours HTTP range requests, the archive is never stored: each map
task streams one byte range, finds the first tar header in it, and aggregates every parquet member that starts
inside its range. Nothing but aggregates reaches the Modal Volume "music-rec-lb".

  map      map_shard      byte range -> per-shard parquet, clustered by bucket = item_key % buckets
                          <tag>/stage1/{track,album}_{ui,items}/shard-NNNNN.parquet
  reduce   reduce_bucket  one bucket of every shard -> exact (user, item) counts and per-item stats
                          <tag>/stage2/{track,album}_{ui,items}/bucket-NNN.parquet
  compact  compact        <tag>/out/tracks.parquet, albums.parquet   (id, key, names, MBID, n_users, n_plays, ...)
                          <tag>/out/user_tracks.parquet, user_albums.parquet   (user_id, id, plays, last_year),
                          only items with at least --min-users distinct listeners

Item keys: track = artist name + track name, album = artist name + release name, compared case-insensitively
after trimming, collapsing whitespace and straightening curly quotes; the key is the low 64 bits of the md5 of
that normalised pair. The most played spelling and the most played MBID of each key are kept for display.
Listens with an empty artist or track name are skipped; listens without a release name count for tracks only.
Users are ListenBrainz's integer user ids; no user names are read or written.

Usage:
  modal run scripts/modal_listenbrainz.py --pilot                      # 4 x 1 GiB slices, ~2.5 minutes, ~$0.02
  modal run --detach scripts/modal_listenbrainz.py --full              # the whole export; rerun to resume
  modal run scripts/modal_listenbrainz.py --tag full-2789 --stage compact --min-users 10    # re-cut the outputs
--stage names the stage to start from (map, reduce, compact); the later ones always follow. A summary lands in
data/cache/listenbrainz_<tag>.json and <tag>/summary.json; fetch tables with e.g.
`modal volume get music-rec-lb full-2789/out/albums.parquet data/external/listenbrainz/`.

Measured in the pilot (Nov 2026): the server gives ~100 MB/s in total however many connections share it, a map task
in Modal's eu region handles ~17 MB/s of dump (~215k listens/s), so more than ~6 map workers only add cost.
"""
import json
import os
import time
from pathlib import Path

import modal

app = modal.App("music-rec-listenbrainz")
image = modal.Image.debian_slim(python_version="3.11").pip_install("duckdb==2.0.1", "requests==2.32.3")
vol = modal.Volume.from_name("music-rec-lb", create_if_missing=True)

VOL = "/vol"
LB_ROOT = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/"
MAP_CPU, MAP_MEM_GB = 2.0, 8
# The dump server is in Germany: one connection gives ~30 MB/s to Modal's eu region and ~6 MB/s to us-east. Pinning a
# broad region bills 1.15x. Read where `modal run` is typed: LB_REGION= (empty) lets Modal place the map tasks anywhere.
MAP_REGION = os.environ.get("LB_REGION", "eu") or None
RED_CPU, RED_MEM_GB = 4.0, 16
CMP_CPU, CMP_MEM_GB = 8.0, 32
USD_PER_CORE_S, USD_PER_GIB_S = 0.0000131, 0.00000222  # modal.com/pricing, Nov 2026
CHUNK = 1 << 20
KINDS = {"track": ("recording_name", "recording_mbid"), "album": ("release_name", "release_mbid")}

# Same normalisation everywhere a key is built; md5 keeps keys stable across DuckDB versions and CPUs.
MACROS = """
CREATE OR REPLACE MACRO norm(s) AS
  lower(trim(regexp_replace(translate(nfc_normalize(s), '’‘“”', '''''""'), '\\s+', ' ', 'g')));
CREATE OR REPLACE MACRO item_key(a, b) AS md5_number_lower(norm(a) || chr(31) || norm(b));
"""


# ----------------------------------------------------------------------------- streaming a byte range of the tar


class RangeStream:
    """Sequential reader over [pos, total) of a URL that reconnects at the current offset when the link drops."""

    def __init__(self, url: str, pos: int, total: int):
        import requests

        self.url, self.pos, self.total = url, pos, total
        self.wire = pos  # offset of the next byte the socket will deliver; pos + unread buffer
        self.sess, self.resp = requests.Session(), None
        self.buf, self.boff = b"", 0
        self.net_bytes = self.reconnects = 0
        self.net_s = 0.0

    def _close(self):
        if self.resp is not None:
            try:
                self.resp.close()
            except Exception:
                pass
            self.resp = None

    def _recv(self, n: int) -> bytes:
        tries, t0 = 0, time.time()
        while True:
            try:
                if self.resp is None:
                    hdr = {"Range": f"bytes={self.wire}-", "Accept-Encoding": "identity"}
                    self.resp = self.sess.get(self.url, headers=hdr, stream=True, timeout=(30, 180))
                    if self.resp.status_code != 206:
                        raise IOError(f"HTTP {self.resp.status_code} for range starting at {self.wire}")
                b = self.resp.raw.read(n)
                if not b:
                    raise IOError("connection closed before the end of the range")
                self.wire += len(b)
                self.net_bytes += len(b)
                self.net_s += time.time() - t0
                return b
            except Exception as e:
                self._close()
                tries += 1
                self.reconnects += 1
                if tries > 8:
                    raise
                print(f"stream error at byte {self.wire}: {e!r}; retry {tries}", flush=True)
                time.sleep(min(60, 2**tries))

    def read(self, n: int) -> bytes:
        """Small buffered read; short only at the end of the file."""
        while len(self.buf) - self.boff < n and self.wire < self.total:
            self.buf = self.buf[self.boff :] + self._recv(min(CHUNK, self.total - self.wire))
            self.boff = 0
        out = self.buf[self.boff : self.boff + n]
        self.boff += len(out)
        self.pos += len(out)
        return out

    def copy_to(self, n: int, f) -> None:
        take = self.buf[self.boff : self.boff + n]
        f.write(take)
        self.boff += len(take)
        self.pos += len(take)
        n -= len(take)
        while n > 0:
            b = self._recv(min(4 * CHUNK, n))
            f.write(b)
            self.pos += len(b)
            n -= len(b)

    def skip(self, n: int) -> None:
        n = min(n, self.total - self.pos)
        avail = len(self.buf) - self.boff
        if n <= avail:
            self.boff += n
            self.pos += n
            return
        self.buf, self.boff = b"", 0
        self.pos += n
        n -= avail
        if n > 32 * CHUNK:  # cheaper to reconnect further on than to drain
            self._close()
            self.wire += n
        else:
            while n > 0:
                n -= len(self._recv(min(4 * CHUNK, n)))


def _octal(b: bytes) -> int:
    if b[:1] == b"\x80":  # GNU base-256 for sizes over 8 GiB
        return int.from_bytes(b[1:], "big")
    s = b.split(b"\0")[0].strip()
    return int(s, 8) if s else 0


def _is_tar_header(b: bytes) -> bool:
    if len(b) < 512 or b[257:262] != b"ustar":
        return False
    try:
        return _octal(b[148:156]) == sum(b[:148]) + 8 * 32 + sum(b[156:512])
    except ValueError:
        return False


def _parse_pax(data: bytes) -> dict:
    out, i = {}, 0
    while i < len(data) and data[i : i + 1].isdigit():
        sp = data.index(b" ", i)
        ln = int(data[i:sp])
        k, _, v = data[sp + 1 : i + ln - 1].partition(b"=")
        out[k.decode()] = v.decode("utf8", "replace")
        i += ln
    return out


def tar_members(stream: RangeStream, start: int, end: int):
    """Yield (name, size) for each regular file whose first header block (its pax header when it has one) lies in
    [start, end). The stream is positioned at the file's data; the caller must consume exactly `size` bytes before
    asking for the next member. `stream` must start at max(0, start - 1024), 512-aligned, so that a pax header just
    before `start` is seen and its file is left to the previous range."""
    h = None
    if stream.pos > 0:  # mid-archive: scan forward block by block for the first valid header
        while stream.pos < min(end, stream.total):
            b = stream.read(512)
            if _is_tar_header(b):
                h = b
                break
        if h is None:
            return
    pax, pax_off = {}, None
    while True:
        if h is None:
            if stream.pos >= stream.total:
                return
            h = stream.read(512)
        off = stream.pos - 512
        if len(h) < 512 or not any(h):  # end-of-archive marker
            return
        if not _is_tar_header(h):
            raise IOError(f"bad tar header at byte {off}")
        size, typ = _octal(h[124:136]), h[156:157]
        if typ in (b"x", b"g"):
            pax, pax_off = _parse_pax(stream.read((size + 511) // 512 * 512)[:size]), off
            h = None
            continue
        entry_off = off if pax_off is None else pax_off
        size = int(pax.get("size", size))
        prefix = h[345:500].split(b"\0")[0].decode("utf8", "replace")
        name = pax.get("path") or (prefix + "/" if prefix else "") + h[:100].split(b"\0")[0].decode("utf8", "replace")
        pax, pax_off, h = {}, None, None
        if entry_off >= end:
            return
        pad = (size + 511) // 512 * 512 - size
        if entry_off >= start and typ in (b"0", b"\0"):
            before = stream.pos
            yield name, size
            if stream.pos != before + size:
                stream.skip(before + size - stream.pos)
            stream.skip(pad)
        else:
            stream.skip(size + pad)


# ----------------------------------------------------------------------------- stage logic (plain functions)


def _connect(path: str, threads: int, mem_gb: float, tmp: str):
    import duckdb

    con = duckdb.connect(path)
    con.execute(f"SET threads={threads}; SET memory_limit='{mem_gb:.1f}GB'; SET temp_directory='{tmp}';")
    con.execute("SET preserve_insertion_order=false;")
    con.execute(MACROS)
    return con


def run_map_shard(url, total, start, end, shard, out_root, buckets, work="/tmp/lb_map", threads=4, mem_gb=5.0) -> dict:
    """Stream [start, end) of the tar and write the four stage-1 tables of this shard under out_root/stage1/."""
    import queue
    import shutil
    import threading

    t_start = time.time()
    shutil.rmtree(work, ignore_errors=True)
    Path(work).mkdir(parents=True)
    stream = RangeStream(url, max(0, start - 1024), total)
    q: queue.Queue = queue.Queue(maxsize=2)
    stop = threading.Event()  # set when the consumer is done or has failed, so the thread never outlives the call

    def put(x):
        while not stop.is_set():
            try:
                return q.put(x, timeout=1)
            except queue.Full:
                pass

    def download():  # keeps the HTTP stream moving while DuckDB works on the previous file
        try:
            for i, (name, size) in enumerate(tar_members(stream, start, end)):
                if stop.is_set():
                    return
                if not name.endswith(".parquet"):
                    continue
                p = f"{work}/in-{i}.parquet"
                with open(p, "wb") as f:
                    stream.copy_to(size, f)
                put((name, p, size))
            put(None)
        except BaseException as e:  # surfaced in the main thread
            put(e)

    threading.Thread(target=download, daemon=True).start()

    con = _connect(f"{work}/acc.duckdb", threads, mem_gb, f"{work}/duck_tmp")
    for kind in KINDS:
        con.execute(f"CREATE TABLE {kind}_ui (user_id INTEGER, key UBIGINT, plays UINTEGER, last_year USMALLINT)")
        con.execute(f"CREATE TABLE {kind}_items (key UBIGINT, artist_name VARCHAR, name VARCHAR, mbid VARCHAR, plays UINTEGER)")
    st = dict(shard=shard, start=start, end=end, files=0, file_bytes=0, rows=0, kept=0, with_recording_mbid=0,
              with_release_mbid=0, with_release_name=0, years={}, sql_s=0.0, first_file="", last_file="")

    def ingest(name, p, size):
        t0 = time.time()
        rows = con.execute("SELECT count(*) FROM read_parquet(?)", [p]).fetchone()[0]
        con.execute(
            """CREATE OR REPLACE TEMP TABLE f AS
               SELECT user_id::INTEGER AS user_id, artist_name, recording_name, nullif(recording_mbid, '') AS recording_mbid,
                      release_name, nullif(release_mbid, '') AS release_mbid, year(listened_at)::USMALLINT AS yr,
                      item_key(artist_name, recording_name) AS track_key,
                      CASE WHEN trim(release_name) <> '' THEN item_key(artist_name, release_name) END AS album_key
               FROM read_parquet(?)
               WHERE trim(artist_name) <> '' AND trim(recording_name) <> ''""",
            [p],
        )
        for kind, (name_col, mbid_col) in KINDS.items():
            where = "" if kind == "track" else "WHERE album_key IS NOT NULL"
            con.execute(f"INSERT INTO {kind}_ui SELECT user_id, {kind}_key, count(*), max(yr) FROM f {where} GROUP BY 1, 2")
            con.execute(
                f"INSERT INTO {kind}_items SELECT {kind}_key, artist_name, {name_col}, {mbid_col}, count(*) "
                f"FROM f {where} GROUP BY ALL"
            )
        kept, rec, rel, relname = con.execute(
            "SELECT count(*), count(recording_mbid), count(release_mbid), count(album_key) FROM f"
        ).fetchone()
        for y, n in con.execute("SELECT yr, count(*) FROM f GROUP BY 1").fetchall():
            st["years"][int(y)] = st["years"].get(int(y), 0) + n
        Path(p).unlink()
        st["files"] += 1
        st["file_bytes"] += size
        st["rows"] += rows
        st["kept"] += kept
        st["with_recording_mbid"] += rec
        st["with_release_mbid"] += rel
        st["with_release_name"] += relname
        st["first_file"] = st["first_file"] or name.rsplit("/", 1)[-1]
        st["last_file"] = name.rsplit("/", 1)[-1]
        st["sql_s"] += time.time() - t0
        print(f"shard {shard}: {name.rsplit('/', 1)[-1]} {size / 1e6:.0f} MB, {rows:,} rows, sql {time.time() - t0:.1f}s, "
              f"net {stream.net_bytes / 1e6 / max(stream.net_s, 1e-9):.0f} MB/s", flush=True)

    try:
        while (item := q.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            ingest(*item)
    finally:
        stop.set()
        stream._close()

    t0 = time.time()
    opts = "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 131072)"
    for kind in KINDS:
        for table, sel in (
            ("ui", "user_id, key, sum(plays)::UINTEGER AS plays, max(last_year) AS last_year"),
            ("items", "key, artist_name, name, mbid, sum(plays)::UINTEGER AS plays"),
        ):
            group = "user_id, key" if table == "ui" else "key, artist_name, name, mbid"
            local = f"{work}/{kind}_{table}.parquet"
            con.execute(
                f"COPY (SELECT (key % {buckets})::USMALLINT AS bucket, {sel} FROM {kind}_{table} "
                f"GROUP BY {group} ORDER BY bucket, key) TO '{local}' {opts}"
            )
            st[f"{kind}_{table}_rows"] = con.execute(f"SELECT count(*) FROM read_parquet('{local}')").fetchone()[0]
            dest = Path(out_root, "stage1", f"{kind}_{table}", f"shard-{shard:05d}.parquet")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, dest)
            st[f"{kind}_{table}_bytes"] = dest.stat().st_size
    con.close()
    st.update(write_s=round(time.time() - t0, 1), net_bytes=stream.net_bytes, net_s=round(stream.net_s, 1),
              reconnects=stream.reconnects, wall_s=round(time.time() - t_start, 1), sql_s=round(st["sql_s"], 1))
    shutil.rmtree(work, ignore_errors=True)
    return st


def run_reduce_bucket(root, bucket, work="/tmp/lb_reduce", threads=8, mem_gb=11.0) -> dict:
    """Merge one bucket of every shard: exact per (user, item) counts, and one row of stats per item."""
    import shutil

    t_start = time.time()
    shutil.rmtree(work, ignore_errors=True)
    Path(work).mkdir(parents=True)
    con = _connect(f"{work}/red.duckdb", threads, mem_gb, f"{work}/duck_tmp")
    out = dict(bucket=bucket)
    opts = "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1048576)"
    for kind in KINDS:
        src = f"{root}/stage1/{kind}"
        con.execute(
            f"""CREATE OR REPLACE TABLE ui AS
                SELECT user_id, key, sum(plays)::UINTEGER AS plays, max(last_year) AS last_year
                FROM read_parquet('{src}_ui/*.parquet') WHERE bucket = {bucket} GROUP BY 1, 2"""
        )
        con.execute(
            f"""CREATE OR REPLACE TABLE items AS
                WITH st AS (SELECT key, count(*) AS n_users, sum(plays) AS n_plays, max(last_year) AS last_year
                            FROM ui GROUP BY 1),
                     v AS (SELECT key, artist_name, name, mbid, sum(plays) AS plays
                           FROM read_parquet('{src}_items/*.parquet') WHERE bucket = {bucket} GROUP BY ALL),
                     nm AS (SELECT key, arg_max({{'artist_name': artist_name, 'name': name}}, plays) AS top,
                                   arg_max(mbid, plays) FILTER (WHERE mbid IS NOT NULL) AS mbid,
                                   coalesce(sum(plays) FILTER (WHERE mbid IS NOT NULL), 0) AS n_plays_mbid
                            FROM v GROUP BY 1)
                SELECT st.key, nm.top.artist_name AS artist_name, nm.top.name AS name, nm.mbid,
                       st.n_users::INTEGER AS n_users, st.n_plays::BIGINT AS n_plays,
                       nm.n_plays_mbid::BIGINT AS n_plays_mbid, st.last_year
                FROM st JOIN nm USING (key)"""
        )
        for table in ("ui", "items"):
            local = f"{work}/{kind}_{table}.parquet"
            con.execute(f"COPY {table} TO '{local}' {opts}")
            dest = Path(root, "stage2", f"{kind}_{table}", f"bucket-{bucket:03d}.parquet")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, dest)
        out[f"{kind}_pairs"], out[f"{kind}_plays"] = con.execute("SELECT count(*), coalesce(sum(plays), 0) FROM ui").fetchone()
        out[f"{kind}_items"] = con.execute("SELECT count(*) FROM items").fetchone()[0]
    con.close()
    shutil.rmtree(work, ignore_errors=True)
    out["wall_s"] = round(time.time() - t_start, 1)
    return out


def run_compact(root, min_users, items_min_users=1, work="/tmp/lb_compact", threads=16, mem_gb=24.0) -> dict:
    """Final tables: items ordered by popularity with dense ids, and user-item counts for items with >= min_users."""
    import shutil

    t_start = time.time()
    shutil.rmtree(work, ignore_errors=True)
    Path(work).mkdir(parents=True)
    Path(root, "out").mkdir(parents=True, exist_ok=True)
    con = _connect(f"{work}/cmp.duckdb", threads, mem_gb, f"{work}/duck_tmp")
    opts = "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1048576)"
    out = dict(min_users=min_users, items_min_users=items_min_users)
    for kind, (name_col, mbid_col) in KINDS.items():
        s2 = f"{root}/stage2/{kind}"
        name_col = "track_name" if kind == "track" else name_col
        items, ui = f"{root}/out/{kind}s.parquet", f"{root}/out/user_{kind}s.parquet"
        con.execute(
            f"""COPY (SELECT (row_number() OVER (ORDER BY n_users DESC, n_plays DESC, key) - 1)::INTEGER AS {kind}_id,
                             key AS {kind}_key, artist_name, name AS {name_col}, mbid AS {mbid_col},
                             n_users, n_plays, n_plays_mbid, last_year
                      FROM read_parquet('{s2}_items/*.parquet') WHERE n_users >= {items_min_users}
                      ORDER BY 1) TO '{work}/items.parquet' {opts}"""
        )
        con.execute(
            f"""CREATE OR REPLACE TABLE idmap AS
                SELECT {kind}_id AS id, {kind}_key AS key FROM read_parquet('{work}/items.parquet')
                WHERE n_users >= {max(min_users, items_min_users)}"""
        )
        con.execute(
            f"""COPY (SELECT u.user_id, m.id AS {kind}_id, u.plays, u.last_year
                      FROM read_parquet('{s2}_ui/*.parquet') u JOIN idmap m USING (key)) TO '{work}/ui.parquet' {opts}"""
        )
        shutil.copyfile(f"{work}/items.parquet", items)
        shutil.copyfile(f"{work}/ui.parquet", ui)
        n, plays, mbid_plays, with_mbid, y0, y1 = con.execute(
            f"SELECT count(*), sum(n_plays), sum(n_plays_mbid), count({mbid_col}), min(last_year), max(last_year) "
            f"FROM read_parquet('{items}')"
        ).fetchone()
        users_all, pairs_all = con.execute(
            f"SELECT count(DISTINCT user_id), count(*) FROM read_parquet('{s2}_ui/*.parquet')"
        ).fetchone()
        users_kept, pairs_kept, plays_kept = con.execute(
            f"SELECT count(DISTINCT user_id), count(*), sum(plays) FROM read_parquet('{ui}')"
        ).fetchone()
        top = con.execute(
            f"SELECT artist_name, {name_col}, {mbid_col}, n_users, n_plays FROM read_parquet('{items}') "
            f"ORDER BY {kind}_id LIMIT 8"
        ).fetchall()
        dist = con.execute(
            f"SELECT count(*) FILTER (WHERE n_users >= 2), count(*) FILTER (WHERE n_users >= 5), "
            f"count(*) FILTER (WHERE n_users >= 10), count(*) FILTER (WHERE n_users >= 50) FROM read_parquet('{items}')"
        ).fetchone()
        out[kind] = dict(
            items=n, plays=int(plays or 0), plays_with_mbid=int(mbid_plays or 0), items_with_mbid=with_mbid,
            last_year_min=y0, last_year_max=y1, users=users_all, pairs=pairs_all,
            items_ge_users={"2": dist[0], "5": dist[1], "10": dist[2], "50": dist[3]},
            kept=dict(items=con.execute("SELECT count(*) FROM idmap").fetchone()[0], users=users_kept,
                      pairs=pairs_kept, plays=int(plays_kept or 0)),
            files={Path(p).name: Path(p).stat().st_size for p in (items, ui)},
            top=[list(r) for r in top],
        )
    con.close()
    shutil.rmtree(work, ignore_errors=True)
    out["wall_s"] = round(time.time() - t_start, 1)
    return out


def latest_spark_dump() -> str:
    """Newest full export whose spark tar is completely published (its .sha256 is written last)."""
    import re

    import requests

    html = requests.get(LB_ROOT + "fullexport/", timeout=60).text
    found = set(re.findall(r'href="(listenbrainz-dump-(\d+)-(\d{8}-\d{6})-full)/"', html))
    for d, i, stamp in sorted(found, key=lambda m: -int(m[1])):
        url = f"{LB_ROOT}fullexport/{d}/listenbrainz-spark-dump-{i}-{stamp}-full.tar"
        if requests.head(url + ".sha256", timeout=60).status_code == 200:
            return url
    raise RuntimeError("no complete spark dump found under " + LB_ROOT + "fullexport/")


def plan_shards(total: int, shard_bytes: int, pilot: bool) -> list:
    """[start, end) byte ranges, 512-aligned. Pilot: four 1 GiB slices spread from the oldest to the newest listens."""
    al = lambda x: x // 512 * 512  # noqa: E731
    if pilot:
        gib = 1 << 30
        starts = [0, al(int(total * 0.40)), al(int(total * 0.75)), al(total - gib)]
        return [[s, min(total, s + gib)] for s in starts]
    step = max(512, al(shard_bytes))
    return [[s, min(total, s + step)] for s in range(0, total, step)]


# ----------------------------------------------------------------------------- Modal functions


def _commit():
    for attempt in range(6):
        try:
            vol.commit()
            return
        except Exception as e:  # concurrent commits from other shards can collide
            print(f"volume commit failed ({e!r}); retry {attempt + 1}", flush=True)
            time.sleep(5 * (attempt + 1))
    vol.commit()


@app.function(image=image, volumes={VOL: vol}, cpu=MAP_CPU, memory=MAP_MEM_GB * 1024, timeout=4 * 3600, region=MAP_REGION,
              retries=modal.Retries(max_retries=2, initial_delay=15.0, backoff_coefficient=2.0))
def map_shard(url: str, total: int, start: int, end: int, shard: int, tag: str, buckets: int) -> dict:
    root = f"{VOL}/{tag}"
    st = run_map_shard(url, total, start, end, shard, root, buckets, threads=int(MAP_CPU * 2), mem_gb=MAP_MEM_GB * 0.6)
    done = Path(root, "stage1", "_done", f"shard-{shard:05d}.json")
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(st))
    _commit()
    return st


@app.function(image=image, volumes={VOL: vol}, cpu=RED_CPU, memory=RED_MEM_GB * 1024, timeout=4 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=15.0))
def reduce_bucket(tag: str, bucket: int) -> dict:
    vol.reload()
    out = run_reduce_bucket(f"{VOL}/{tag}", bucket, threads=int(RED_CPU * 2), mem_gb=RED_MEM_GB * 0.7)
    _commit()
    return out


@app.function(image=image, volumes={VOL: vol}, cpu=CMP_CPU, memory=CMP_MEM_GB * 1024, timeout=8 * 3600)
def compact(tag: str, min_users: int, items_min_users: int) -> dict:
    vol.reload()
    out = run_compact(f"{VOL}/{tag}", min_users, items_min_users, threads=int(CMP_CPU * 2), mem_gb=CMP_MEM_GB * 0.75)
    _commit()
    return out


@app.function(image=image, volumes={VOL: vol}, cpu=0.5, memory=1024, timeout=24 * 3600)
def pipeline(cfg: dict) -> dict:
    """Orchestrates the stages from inside Modal, so a detached run survives the laptop going to sleep."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    import requests

    t_start = time.time()
    tag, stage, workers = cfg["tag"], cfg["stage"], cfg["workers"]
    root = Path(VOL, tag)
    vol.reload()
    if cfg["fresh"] and stage == "all" and root.exists():
        shutil.rmtree(root)
        _commit()
    plan_path = root / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if stage in ("all", "map"):
            for k in ("url", "shard_gb", "buckets", "pilot"):
                if cfg.get(k) not in (None, "", plan[k]) and cfg[k] != plan[k]:
                    raise RuntimeError(f"{tag}/plan.json has {k}={plan[k]!r}, not {cfg[k]!r}: use --fresh or another --tag")
    else:
        if stage not in ("all", "map"):
            raise RuntimeError(f"nothing to {stage}: {tag}/plan.json does not exist")
        url = cfg["url"] or latest_spark_dump()
        total = int(requests.head(url, timeout=60, allow_redirects=True).headers["content-length"])
        plan = dict(url=url, total=total, shard_gb=cfg["shard_gb"], buckets=cfg["buckets"], pilot=cfg["pilot"],
                    shards=plan_shards(total, int(cfg["shard_gb"] * (1 << 30)), cfg["pilot"]))
        root.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(plan))
        _commit()
    cost = lambda secs, cpu, gb: secs * (cpu * USD_PER_CORE_S + gb * USD_PER_GIB_S)  # noqa: E731
    summary = dict(tag=tag, url=plan["url"], dump_bytes=plan["total"], pilot=plan["pilot"], buckets=plan["buckets"],
                   n_shards=len(plan["shards"]), workers=workers)

    if stage in ("all", "map"):
        done_dir = root / "stage1" / "_done"
        todo = [(i, s, e) for i, (s, e) in enumerate(plan["shards"]) if not (done_dir / f"shard-{i:05d}.json").exists()]
        print(f"map: {len(todo)} of {len(plan['shards'])} shards to do, {workers} at a time", flush=True)
        t0 = time.time()

        def one(job):
            i, s, e = job
            st = map_shard.remote(plan["url"], plan["total"], s, e, i, tag, plan["buckets"])
            print(f"map: shard {i} done, {st['files']} files, {st['rows']:,} listens, {st['wall_s']}s", flush=True)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, todo))
        summary["map_wall_s"] = round(time.time() - t0, 1)
        vol.reload()

    stats = [json.loads(p.read_text()) for p in sorted((root / "stage1" / "_done").glob("shard-*.json"))]
    if len(stats) != len(plan["shards"]):
        raise RuntimeError(f"{len(stats)} of {len(plan['shards'])} shards are done; rerun with --stage map")
    tot = {k: sum(s[k] for s in stats) for k in ("files", "file_bytes", "net_bytes", "rows", "kept", "with_recording_mbid",
                                                  "with_release_mbid", "with_release_name", "wall_s", "net_s", "sql_s",
                                                  "write_s", "reconnects")}
    years: dict = {}
    for s in stats:
        for y, n in s["years"].items():
            years[int(y)] = years.get(int(y), 0) + n
    kept = max(tot["kept"], 1)
    summary["map"] = dict(
        **tot,
        skipped_missing_artist_or_track=tot["rows"] - tot["kept"],
        share_recording_mbid=round(tot["with_recording_mbid"] / kept, 4),
        share_release_mbid=round(tot["with_release_mbid"] / kept, 4),
        share_release_name=round(tot["with_release_name"] / kept, 4),
        year_min=min(years) if years else None, year_max=max(years) if years else None,
        years={str(y): years[y] for y in sorted(years)},
        stage1_bytes=sum(v for s in stats for k, v in s.items() if k.endswith("_bytes") and k[:5] in ("track", "album")),
        net_mb_s_per_worker=round(tot["net_bytes"] / 1e6 / max(tot["net_s"], 1e-9), 1),
        dump_mb_s_per_worker=round(tot["file_bytes"] / 1e6 / max(tot["wall_s"], 1e-9), 1),
        listens_s_per_worker=round(tot["rows"] / max(tot["wall_s"], 1e-9)),
        region=cfg.get("region") or "any",
        cost_usd=round(cost(tot["wall_s"], MAP_CPU, MAP_MEM_GB) * (1.15 if cfg.get("region") else 1.0), 4),
        shards=[{k: s[k] for k in ("shard", "start", "end", "files", "first_file", "last_file", "file_bytes", "net_bytes",
                                   "rows", "wall_s", "net_s", "sql_s", "write_s", "reconnects")}
                | {"years": [min(map(int, s["years"])), max(map(int, s["years"]))] if s["years"] else []} for s in stats],
    )

    if stage in ("all", "map", "reduce"):
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=min(plan["buckets"], 16)) as ex:  # volume-bound, not server-bound
            red = list(ex.map(lambda b: reduce_bucket.remote(tag, b), range(plan["buckets"])))
        vol.reload()
        (root / "stage2").mkdir(parents=True, exist_ok=True)
        (root / "stage2" / "_reduce.json").write_text(json.dumps(dict(wall_s=round(time.time() - t0, 1), buckets=red)))
        _commit()
    vol.reload()
    red = json.loads((root / "stage2" / "_reduce.json").read_text())
    summary["reduce"] = dict(wall_s=red["wall_s"], task_s=round(sum(b["wall_s"] for b in red["buckets"]), 1),
                             cost_usd=round(cost(sum(b["wall_s"] for b in red["buckets"]), RED_CPU, RED_MEM_GB), 4))

    t0 = time.time()
    cmp = compact.remote(tag, cfg["min_users"], cfg["items_min_users"])
    summary["compact"] = dict(wall_s=round(time.time() - t0, 1), task_s=cmp.pop("wall_s"),
                              cost_usd=round(cost(time.time() - t0, CMP_CPU, CMP_MEM_GB), 4))
    summary.update(cmp)
    summary["check_track_plays_equal_kept_listens"] = summary["track"]["plays"] == tot["kept"]
    summary["wall_s"] = round(time.time() - t_start, 1)
    summary["cost_usd_est"] = round(summary["map"]["cost_usd"] + summary["reduce"]["cost_usd"]
                                    + summary["compact"]["cost_usd"] + cost(time.time() - t_start, 0.5, 1), 4)
    vol.reload()
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    _commit()
    return summary


@app.local_entrypoint()
def main(pilot: bool = False, full: bool = False, url: str = "", tag: str = "", stage: str = "all",
         shard_gb: float = 2.0, workers: int = 6, buckets: int = 32, min_users: int = 5, items_min_users: int = 1,
         fresh: bool = False):
    if stage not in ("all", "map", "reduce", "compact"):
        raise SystemExit("--stage must be one of all, map, reduce, compact")
    if stage in ("all", "map") and pilot == full:
        raise SystemExit("pass exactly one of --pilot (four 1 GiB slices) or --full (the whole export)")
    if not pilot and not tag and not url and stage not in ("all", "map"):
        raise SystemExit("--stage reduce/compact needs --tag (or --pilot)")
    if pilot:
        tag, workers, buckets, fresh = tag or "pilot", min(workers, 4), min(buckets, 8), fresh or stage == "all"
    elif not tag:
        url = url or latest_spark_dump()
        tag = "full-" + url.rsplit("/", 1)[-1].split("-")[3]
    cfg = dict(pilot=pilot, url=url, tag=tag, stage=stage, shard_gb=shard_gb, workers=workers, buckets=buckets,
               min_users=min_users, items_min_users=items_min_users, fresh=fresh, region=MAP_REGION)
    print("config:", cfg)
    summary = pipeline.remote(cfg)
    out = Path(__file__).resolve().parents[1] / "data" / "cache" / f"listenbrainz_{tag}.json"
    out.write_text(json.dumps(summary, indent=1))
    brief = {k: summary[k] for k in ("tag", "url", "n_shards", "wall_s", "cost_usd_est")}
    brief.update(listens=summary["map"]["rows"], users=summary["track"]["users"], tracks=summary["track"]["items"],
                 albums=summary["album"]["items"])
    print(json.dumps(brief, indent=1))
    print("wrote", out, "- tables are in volume music-rec-lb under", f"{tag}/out/")
