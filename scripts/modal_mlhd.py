"""MLHD+ (Last.fm listening histories: about 27 billion plays from 583k people, 2005-2013) on Modal CPUs.

Source: https://data.metabrainz.org/pub/musicbrainz/listenbrainz/mlhd/  (non-commercial use only)
  mlhdplus-complete-{0..f}.tar, 15 GB each, uncompressed tars of XX/<listener uuid>.txt.zst, one file per listener,
  one line per play: unix time, artist MBIDs, release MBID, recording MBID (tab separated, oldest first).
There are no names in it, only MusicBrainz ids. Names come from MusicBrainz's canonical data dump (CC0), the table
ListenBrainz itself maps listens with, so a play here gets the same (artist, title) item key as the same recording
in scripts/modal_listenbrainz.py and the two sources can be trained on together.

Everything lands on the Modal Volume "music-rec-lb":
  canon/lookup.parquet       recording MBID -> rec_id (a merged duplicate points at its canonical recording)
  canon/recordings.parquet   rec_id -> artist, track and album names, item keys
  <tag>/events/shard-N.parquet        every play in order: uid, ts, rec_id (sorted by uid, ts). Kept whole, because a
                                      model that reads listening as a sequence needs the order, not just the counts.
  <tag>/stage1/{track,album}_{ui,items}/shard-N.parquet   the same per-shard tables the ListenBrainz job writes
  <tag>/stage2/...                    exact listener x item counts per key bucket (the ListenBrainz job's reduce)
  <out>/out/{tracks,albums,user_tracks,user_albums}.parquet   ListenBrainz and MLHD+ together, in the layout
                                      scripts/modal_lb_train.py reads. MLHD+ listeners get ids from 100,000,000 up.

Usage (runs entirely on Modal, so the laptop can sleep):
  modal deploy scripts/modal_mlhd.py
  python -c "import modal; print(modal.Function.from_name('music-rec-mlhd', 'pipeline').spawn(dict(pilot=True)).object_id)"
  python -c "import modal; print(modal.Function.from_name('music-rec-mlhd', 'pipeline').spawn(dict()).object_id)"
cfg keys: pilot (two 192 MiB slices), tag, stage (map | reduce | merge, the later ones follow), workers, shard_gb,
lb_tag (the ListenBrainz run to merge with), out (tag of the merged tables), min_users.
Progress: modal volume get music-rec-lb <tag>/summary.json -
"""
import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("music-rec-mlhd")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("duckdb==2.0.1", "requests==2.32.3", "zstandard==0.23.0")
    .add_local_file(HERE / "modal_listenbrainz.py", "/root/lbjob.py")  # its tar streaming, key macros and reduce are reused
)
vol = modal.Volume.from_name("music-rec-lb")

VOL = "/vol"
CANON_DIR = f"{VOL}/canon"
MLHD = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/mlhd/"
CANON = "https://data.metabrainz.org/pub/musicbrainz/canonical_data/"
REGION = os.environ.get("LB_REGION", "eu") or None  # the server is in Germany
BUCKETS = 32  # as in the ListenBrainz job
USER_OFFSET = 100_000_000
OPTS = "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1048576)"
KINDS = {"track": ("track_key", "recording_name", "recording_mbid", "track_name"), "album": ("album_key", "release_name", "release_mbid", "release_name")}


def _commit():
    for attempt in range(6):
        try:
            vol.commit()
            return
        except Exception as e:  # concurrent commits from other shards can collide
            print(f"volume commit failed ({e!r}); retry {attempt + 1}", flush=True)
            time.sleep(5 * (attempt + 1))
    vol.commit()


@app.function(image=image, volumes={VOL: vol}, cpu=8, memory=48 * 1024, timeout=3 * 3600, region=REGION,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def prepare() -> dict:
    """MusicBrainz canonical data -> recording MBID lookup and names."""
    import re
    import shutil
    import tarfile

    import requests
    import zstandard

    import lbjob

    t0 = time.time()
    d = sorted(re.findall(r'href="(musicbrainz-canonical-dump-[\d-]+)/"', requests.get(CANON, timeout=60).text))[-1]
    work = Path("/tmp/canon")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    want = {"canonical_musicbrainz_data.csv", "canonical_recording_redirect.csv"}
    with requests.get(f"{CANON}{d}/{d}.tar.zst", stream=True, timeout=(30, 300)) as r:
        r.raise_for_status()
        with zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(r.raw) as z, tarfile.open(fileobj=z, mode="r|") as t:
            for m in t:
                name = m.name.rsplit("/", 1)[-1]
                if name in want:
                    with open(work / name, "wb") as f:
                        shutil.copyfileobj(t.extractfile(m), f, 1 << 22)
                    print(f"{name}: {m.size / 1e9:.1f} GB", flush=True)
    con = lbjob._connect(f"{work}/c.duckdb", 16, 36.0, f"{work}/duck_tmp")
    con.execute(f"""CREATE TABLE rec AS
        SELECT id::UINTEGER AS rec_id, recording_mbid::UUID AS mbid, artist_credit_name AS artist_name, recording_name, release_name,
               release_mbid, recording_mbid, item_key(artist_credit_name, recording_name) AS track_key,
               CASE WHEN trim(release_name) <> '' THEN item_key(artist_credit_name, release_name) END AS album_key
        FROM read_csv('{work}/canonical_musicbrainz_data.csv', header=true, all_varchar=true)
        WHERE trim(artist_credit_name) <> '' AND trim(recording_name) <> ''""")
    con.execute(f"""CREATE TABLE red AS SELECT #1::UUID AS src, #2::UUID AS dst
                    FROM read_csv('{work}/canonical_recording_redirect.csv', header=true, all_varchar=true)""")
    con.execute("CREATE TABLE direct AS SELECT mbid, min(rec_id) AS rec_id FROM rec GROUP BY 1")
    con.execute("""CREATE TABLE lk AS
        SELECT d.mbid, coalesce(c.rec_id, d.rec_id) AS rec_id
        FROM direct d LEFT JOIN red ON (red.src = d.mbid) LEFT JOIN direct c ON (c.mbid = red.dst)
        UNION ALL
        SELECT red.src, c.rec_id FROM red JOIN direct c ON (c.mbid = red.dst) ANTI JOIN direct d ON (d.mbid = red.src)""")
    con.execute("CREATE TABLE lk1 AS SELECT mbid, min(rec_id) AS rec_id FROM lk GROUP BY 1")
    Path(CANON_DIR).mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY lk1 TO '{work}/lookup.parquet' {OPTS}")
    con.execute(f"""COPY (SELECT rec_id, artist_name, recording_name, release_name, release_mbid, recording_mbid, track_key, album_key
                          FROM rec SEMI JOIN lk1 USING (rec_id) ORDER BY rec_id) TO '{work}/recordings.parquet' {OPTS}""")
    out = dict(dump=d, recordings=con.execute("SELECT count(*) FROM rec").fetchone()[0],
               redirects=con.execute("SELECT count(*) FROM red").fetchone()[0],
               lookup=con.execute("SELECT count(*) FROM lk1").fetchone()[0],
               sample=con.execute("SELECT artist_name, recording_name, release_name FROM rec USING SAMPLE 3").fetchall())
    con.close()
    for f in ("lookup.parquet", "recordings.parquet"):
        shutil.copyfile(work / f, f"{CANON_DIR}/{f}")
    out["wall_s"] = round(time.time() - t0, 1)
    Path(CANON_DIR, "meta.json").write_text(json.dumps(out))
    _commit()
    return out


@app.function(image=image, volumes={VOL: vol}, cpu=4, memory=24 * 1024, timeout=3 * 3600, region=REGION,
              retries=modal.Retries(max_retries=2, initial_delay=15.0, backoff_coefficient=2.0))
def map_shard(url: str, total: int, start: int, end: int, shard: int, tag: str) -> dict:
    """Stream [start, end) of one tar: every listener file that starts in it becomes ordered events and stage-1 tables."""
    import shutil

    import lbjob

    t_start = time.time()
    vol.reload()
    root, work = f"{VOL}/{tag}", "/tmp/mlhd_map"
    shutil.rmtree(work, ignore_errors=True)
    batch = Path(work, "batch")
    batch.mkdir(parents=True)
    con = lbjob._connect(f"{work}/acc.duckdb", 8, 15.0, f"{work}/duck_tmp")
    con.execute(f"CREATE TABLE lk AS SELECT * FROM read_parquet('{CANON_DIR}/lookup.parquet')")
    con.execute("CREATE TABLE ev (uid INTEGER, ts UINTEGER, rec_id UINTEGER)")
    st = dict(shard=shard, url=url.rsplit("/", 1)[-1], start=start, end=end, users=0, rows=0, mapped=0, file_bytes=0, sql_s=0.0)

    def flush():
        t0 = time.time()
        con.execute(f"""CREATE OR REPLACE TEMP TABLE b AS
            SELECT parse_filename(filename, true)::INTEGER AS uid, e.ts, lk.rec_id
            FROM read_csv('{batch}/*.zst', delim='\t', header=false, quote='', escape='', auto_detect=false, filename=true,
                          compression='zstd', null_padding=true, ignore_errors=true,
                          columns={{'ts': 'BIGINT', 'a': 'VARCHAR', 'rl': 'VARCHAR', 'rc': 'VARCHAR'}}) e
            LEFT JOIN lk ON (try_cast(e.rc AS UUID) = lk.mbid)""")
        rows, mapped = con.execute("SELECT count(*), count(rec_id) FROM b").fetchone()
        con.execute("INSERT INTO ev SELECT uid, ts::UINTEGER, rec_id FROM b WHERE rec_id IS NOT NULL AND ts BETWEEN 1 AND 4294967295")
        st["rows"] += rows
        st["mapped"] += mapped
        st["sql_s"] += time.time() - t0
        for f in batch.iterdir():
            f.unlink()

    stream = lbjob.RangeStream(url, max(0, start - 1024), total)
    pending = 0
    try:
        for name, size in lbjob.tar_members(stream, start, end):
            if not name.endswith(".txt.zst"):
                continue
            with open(batch / f"{shard * 65536 + st['users']}.zst", "wb") as f:
                stream.copy_to(size, f)
            st["users"] += 1
            st["file_bytes"] += size
            pending += size
            if pending >= 384 << 20:
                flush()
                pending = 0
                print(f"shard {shard}: {st['users']} listeners, {st['rows']:,} plays, net "
                      f"{stream.net_bytes / 1e6 / max(stream.net_s, 1e-9):.0f} MB/s", flush=True)
        if pending:
            flush()
    finally:
        stream._close()

    t0 = time.time()
    put = lambda local, sub: (Path(root, sub).parent.mkdir(parents=True, exist_ok=True), shutil.copyfile(local, Path(root, sub)))  # noqa: E731
    con.execute(f"COPY (SELECT uid, ts, rec_id FROM ev ORDER BY uid, ts) TO '{work}/events.parquet' {OPTS}")
    put(f"{work}/events.parquet", f"events/shard-{shard:05d}.parquet")
    st["events_bytes"] = Path(work, "events.parquet").stat().st_size
    con.execute("""CREATE TABLE ui AS SELECT uid, rec_id, count(*)::UINTEGER AS plays, max(year(to_timestamp(ts)))::USMALLINT AS last_year
                   FROM ev GROUP BY 1, 2""")
    con.execute(f"CREATE TABLE r AS SELECT * FROM read_parquet('{CANON_DIR}/recordings.parquet') SEMI JOIN (SELECT DISTINCT rec_id FROM ui) USING (rec_id)")
    for kind, (key, name, mbid, _) in KINDS.items():
        con.execute(f"""CREATE OR REPLACE TABLE k AS
            SELECT r.{key} AS key, ui.uid + {USER_OFFSET} AS user_id, r.artist_name, r.{name} AS name, r.{mbid} AS mbid, ui.plays, ui.last_year
            FROM ui JOIN r USING (rec_id) WHERE r.{key} IS NOT NULL""")
        for table, sel, group in (
            ("ui", "user_id, key, sum(plays)::UINTEGER AS plays, max(last_year) AS last_year", "user_id, key"),
            ("items", "key, artist_name, name, mbid, sum(plays)::UINTEGER AS plays", "key, artist_name, name, mbid"),
        ):
            local = f"{work}/{kind}_{table}.parquet"
            con.execute(f"COPY (SELECT (key % {BUCKETS})::USMALLINT AS bucket, {sel} FROM k GROUP BY {group} ORDER BY bucket, key) "
                        f"TO '{local}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 131072)")
            put(local, f"stage1/{kind}_{table}/shard-{shard:05d}.parquet")
            st[f"{kind}_{table}_rows"] = con.execute(f"SELECT count(*) FROM read_parquet('{local}')").fetchone()[0]
    st["years"] = con.execute("SELECT min(year(to_timestamp(ts))), max(year(to_timestamp(ts))) FROM ev").fetchone()
    st["top"] = con.execute("SELECT artist_name, name, count(DISTINCT user_id), sum(plays) FROM k GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 5").fetchall()
    con.close()
    st.update(write_s=round(time.time() - t0, 1), sql_s=round(st["sql_s"], 1), net_bytes=stream.net_bytes, reconnects=stream.reconnects,
              wall_s=round(time.time() - t_start, 1))
    done = Path(root, "stage1", "_done", f"shard-{shard:05d}.json")
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(st))
    shutil.rmtree(work, ignore_errors=True)
    _commit()
    return st


@app.function(image=image, volumes={VOL: vol}, cpu=8, memory=48 * 1024, timeout=6 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=15.0))
def reduce_bucket(tag: str, bucket: int) -> dict:
    import lbjob

    vol.reload()
    out = lbjob.run_reduce_bucket(f"{VOL}/{tag}", bucket, threads=16, mem_gb=34.0)
    _commit()
    return out


@app.function(image=image, volumes={VOL: vol}, cpu=16, memory=128 * 1024, timeout=12 * 3600)
def merge(tag: str, lb_tag: str, out_tag: str, min_users: int) -> dict:
    """ListenBrainz's final tables and this run's reduced tables -> one set of tables with new dense ids.
    A listener is never in both (different id ranges), so listener counts add. ListenBrainz pairs exist only for
    items that had at least its own --min-users listeners there; the rest of its long tail is not recoverable here."""
    import shutil

    import lbjob

    t0 = time.time()
    vol.reload()
    work = "/tmp/merge"
    shutil.rmtree(work, ignore_errors=True)
    Path(work).mkdir(parents=True)
    Path(VOL, out_tag, "out").mkdir(parents=True, exist_ok=True)
    con = lbjob._connect(f"{work}/m.duckdb", 32, 100.0, f"{work}/duck_tmp")
    res = dict(min_users=min_users)
    for kind, (_, _, mbid, name_col) in KINDS.items():
        lb, s2 = f"{VOL}/{lb_tag}/out", f"{VOL}/{tag}/stage2/{kind}"
        con.execute(f"""CREATE OR REPLACE TABLE items AS
            WITH a AS (SELECT {kind}_key AS key, artist_name, {name_col} AS name, {mbid} AS mbid, n_users, n_plays, last_year
                       FROM read_parquet('{lb}/{kind}s.parquet')
                       UNION ALL
                       SELECT key, artist_name, name, mbid, n_users, n_plays, CASE WHEN last_year BETWEEN 2002 AND 2014 THEN last_year END
                       FROM read_parquet('{s2}_items/*.parquet'))  -- a few plays carry junk timestamps
            SELECT key, arg_max(artist_name, n_plays) AS artist_name, arg_max(name, n_plays) AS name,
                   arg_max(mbid, n_plays) FILTER (WHERE mbid IS NOT NULL) AS mbid,
                   sum(n_users)::INTEGER AS n_users, sum(n_plays)::BIGINT AS n_plays, max(last_year) AS last_year
            FROM a GROUP BY key""")
        con.execute(f"""COPY (SELECT (row_number() OVER (ORDER BY n_users DESC, n_plays DESC, key) - 1)::INTEGER AS {kind}_id, key AS {kind}_key,
                                     artist_name, name AS {name_col}, mbid AS {mbid}, n_users, n_plays, last_year
                              FROM items ORDER BY 1) TO '{work}/items.parquet' {OPTS}""")
        con.execute(f"CREATE OR REPLACE TABLE idmap AS SELECT {kind}_id AS id, {kind}_key AS key FROM read_parquet('{work}/items.parquet') WHERE n_users >= {min_users}")
        con.execute(f"""COPY (
            SELECT u.user_id, m.id AS {kind}_id, u.plays, u.last_year
            FROM read_parquet('{lb}/user_{kind}s.parquet') u JOIN read_parquet('{lb}/{kind}s.parquet') o USING ({kind}_id) JOIN idmap m ON (m.key = o.{kind}_key)
            UNION ALL
            SELECT u.user_id, m.id, u.plays, u.last_year FROM read_parquet('{s2}_ui/*.parquet') u JOIN idmap m USING (key)
            ) TO '{work}/ui.parquet' {OPTS}""")
        shutil.copyfile(f"{work}/items.parquet", f"{VOL}/{out_tag}/out/{kind}s.parquet")
        shutil.copyfile(f"{work}/ui.parquet", f"{VOL}/{out_tag}/out/user_{kind}s.parquet")
        users, pairs, plays = con.execute(f"SELECT count(DISTINCT user_id), count(*), sum(plays) FROM read_parquet('{work}/ui.parquet')").fetchone()
        res[kind] = dict(items=con.execute("SELECT count(*) FROM items").fetchone()[0], kept_items=con.execute("SELECT count(*) FROM idmap").fetchone()[0],
                         users=users, pairs=pairs, plays=int(plays or 0), ui_bytes=Path(work, "ui.parquet").stat().st_size,
                         top=con.execute(f"SELECT artist_name, {name_col}, n_users FROM read_parquet('{work}/items.parquet') ORDER BY {kind}_id LIMIT 8").fetchall())
        print(kind, res[kind], flush=True)
    con.close()
    res["wall_s"] = round(time.time() - t0, 1)
    Path(VOL, out_tag, "merge.json").write_text(json.dumps(res))
    _commit()
    return res


@app.function(image=image, volumes={VOL: vol}, cpu=0.5, memory=1024, timeout=24 * 3600)
def pipeline(cfg: dict) -> dict:
    """Runs the stages from inside Modal. Finished shards and buckets are skipped, so a rerun resumes."""
    from concurrent.futures import ThreadPoolExecutor

    import requests

    t_start = time.time()
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("tag") or ("mlhd-pilot" if pilot else "mlhd")
    stage, workers = cfg.get("stage", "map"), int(cfg.get("workers", 8))
    root = Path(VOL, tag)
    vol.reload()
    summary = dict(tag=tag, pilot=pilot)
    if not Path(CANON_DIR, "lookup.parquet").exists():
        summary["canon"] = prepare.remote()
        print("canonical data:", summary["canon"], flush=True)
        vol.reload()

    if stage == "map":
        plan_path = root / "plan.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
        else:
            al, step, plan = (lambda x: x // 512 * 512), int(float(cfg.get("shard_gb", 2.0)) * (1 << 30)), []
            for t in ("0", "a") if pilot else "0123456789abcdef":
                url = f"{MLHD}mlhdplus-complete-{t}.tar"
                total = int(requests.head(url, timeout=60, allow_redirects=True).headers["content-length"])
                if pilot:
                    s = 0 if t == "0" else al(total // 2)
                    plan.append([url, total, s, s + (192 << 20)])
                else:
                    plan += [[url, total, s, min(total, s + step)] for s in range(0, total, step)]
            root.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(plan))
            _commit()
        done = root / "stage1" / "_done"
        todo = [(i, *p) for i, p in enumerate(plan) if not (done / f"shard-{i:05d}.json").exists()]
        print(f"map: {len(todo)} of {len(plan)} shards to do, {workers} at a time", flush=True)

        def one(job):
            i, url, total, s, e = job
            st = map_shard.remote(url, total, s, e, i, tag)
            print(f"map: shard {i} done, {st['users']} listeners, {st['rows']:,} plays ({st['mapped'] / max(st['rows'], 1):.1%} named), {st['wall_s']}s", flush=True)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, todo))
        vol.reload()
    stats = [json.loads(p.read_text()) for p in sorted((root / "stage1" / "_done").glob("shard-*.json"))]
    tot = {k: sum(s[k] for s in stats) for k in ("users", "rows", "mapped", "file_bytes", "events_bytes", "wall_s", "sql_s", "write_s", "reconnects")}
    summary["map"] = dict(shards=len(stats), **tot, share_named=round(tot["mapped"] / max(tot["rows"], 1), 4),
                          years=[min(s["years"][0] for s in stats), max(s["years"][1] for s in stats)],
                          cost_usd=round(tot["wall_s"] * (4 * 0.0000131 + 24 * 0.00000222) * 1.25, 2), top_first_shard=stats[0]["top"])
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    _commit()
    if pilot and stage == "map":
        return summary

    if stage in ("map", "reduce"):
        t0 = time.time()
        s2 = root / "stage2" / "album_items"
        todo = [b for b in range(BUCKETS) if not (s2 / f"bucket-{b:03d}.parquet").exists()]
        with ThreadPoolExecutor(max_workers=8) as ex:
            red = list(ex.map(lambda b: reduce_bucket.remote(tag, b), todo))
        summary["reduce"] = dict(buckets=len(red), wall_s=round(time.time() - t0, 1), task_s=round(sum(b["wall_s"] for b in red), 1),
                                 track_pairs=sum(b["track_pairs"] for b in red), album_pairs=sum(b["album_pairs"] for b in red))
        vol.reload()
    summary["merge"] = merge.remote(tag, cfg.get("lb_tag", "full-2789"), cfg.get("out", "lbmlhd"), int(cfg.get("min_users", 5)))
    summary["wall_s"] = round(time.time() - t_start, 1)
    vol.reload()
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    (root / "DONE").write_text(str(time.time()))
    _commit()
    return summary
