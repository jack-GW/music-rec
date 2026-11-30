"""Prepare crawled Deezer albums for scoring: de-duplicate editions, drop what the rating
catalogue already covers, and write the texts for the encoder.

Output: data/processed/dz_albums.parquet (one row per distinct album) and data/cache/dz/texts.json.
Albums already in the rating catalogue are kept in data/processed/aoty_dz_links.parquet,
which gives those catalogue items a Deezer id without any search.
"""
import json
import sqlite3

import pandas as pd

from musicrec.catalog import DB, album_text
from musicrec.load import ROOT
from musicrec.match import Index, base_key, strip_edition

con = sqlite3.connect(DB)
d = pd.read_sql(
    "SELECT a.dz_album, a.dz_artist, r.name AS artist, a.title, a.date, a.type, a.fans, r.hop, r.links "
    "FROM albums a JOIN artists r USING(dz_artist) WHERE a.type IN ('album','ep')", con)
d["bk"] = [base_key(a, t) for a, t in zip(d.artist, d.title)]
junk = d.title.str.contains(r"\b(karaoke|tribute to|instrumental version|commentary|playlist)\b", case=False, regex=True)
d = d[~junk].sort_values("fans", ascending=False).drop_duplicates("bk")  # keep the most-followed edition
d["clean_title"] = d.title.map(strip_edition)

A = pd.read_parquet(ROOT / "data/external/aoty/albums.parquet")
ix = Index(A.artist, A.title, A["item"])
d["aoty_item"] = [ix.find(a, t) for a, t in zip(d.artist, d.clean_title)]
links = d.dropna(subset=["aoty_item"]).astype({"aoty_item": int})[["aoty_item", "dz_album", "fans"]]
links.sort_values("fans", ascending=False).drop_duplicates("aoty_item").to_parquet(ROOT / "data/processed/aoty_dz_links.parquet", index=False)

new = d[d.aoty_item.isna()].drop(columns=["aoty_item", "bk"]).reset_index(drop=True)
new.to_parquet(ROOT / "data/processed/dz_albums.parquet", index=False)
(ROOT / "data/cache/dz").mkdir(parents=True, exist_ok=True)
texts = [album_text(a, t, dt, k) for a, t, dt, k in zip(new.artist, new.clean_title, new.date, new.type)]
(ROOT / "data/cache/dz/texts.json").write_text(json.dumps(texts))
print(f"{len(d):,} distinct crawled albums/EPs; {len(links):,} already in the rating catalogue; {len(new):,} new")
print("new by year:", new.date.str[:4].value_counts().sort_index().tail(6).to_dict())
print(texts[:3])
