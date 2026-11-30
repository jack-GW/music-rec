"""Turn the raw Album of the Year dump into tidy tables.

Input : data/external/aoty_user_ratings_yodyamahesa/large/{albums,ratings}.csv
Output: data/external/aoty/albums.parquet  (item, aoty_id, artist, title, year, genres, label, n, mean)
        data/external/aoty/ratings.parquet (user, item, rating)   -- user and item are dense integer ids
Usernames are replaced by integer ids; nothing from this dataset is committed to git.
"""
import re

import numpy as np
import pandas as pd

from musicrec.load import ROOT

SRC = ROOT / "data/external/aoty_user_ratings_yodyamahesa/large"
OUT = ROOT / "data/external/aoty"
OUT.mkdir(parents=True, exist_ok=True)

a = pd.read_csv(SRC / "albums.csv", sep=";", on_bad_lines="skip")
r = pd.read_csv(SRC / "ratings.csv", sep=";", on_bad_lines="skip", usecols=["link_album", "user", "rating_album"])


def aoty_id(link: pd.Series) -> pd.Series:
    return pd.to_numeric(link.str.extract(r"/album/(\d+)-")[0], errors="coerce")


a["aoty_id"] = aoty_id(a["link_album"])
r["aoty_id"] = aoty_id(r["link_album"])
a = a.dropna(subset=["aoty_id", "artis", "album"]).drop_duplicates("aoty_id")
r = r.dropna(subset=["aoty_id"]).drop_duplicates(["user", "aoty_id"])
r = r[r["aoty_id"].isin(a["aoty_id"])]

a["year"] = pd.to_numeric(a["tanggal_rilis"].astype(str).str.extract(r"((?:19|20)\d\d)")[0], errors="coerce").astype("Int64")
a["genres"] = a["genre"].fillna("").map(lambda s: ", ".join(g.strip() for g in re.split(r";\||;|\|", s) if g.strip()))

stats = r.groupby("aoty_id")["rating_album"].agg(n="size", mean="mean")
a = a.merge(stats, on="aoty_id", how="inner").sort_values("n", ascending=False).reset_index(drop=True)
a["item"] = np.arange(len(a))
a = a.rename(columns={"artis": "artist", "album": "title"})[
    ["item", "aoty_id", "artist", "title", "year", "genres", "label", "n", "mean"]
]

r["item"] = r["aoty_id"].map(dict(zip(a["aoty_id"], a["item"])))
r["user"] = pd.factorize(r["user"])[0]
r = r.dropna(subset=["item"]).astype({"item": int})
r = r.rename(columns={"rating_album": "rating"})[["user", "item", "rating"]].astype({"rating": np.float32})

a.to_parquet(OUT / "albums.parquet", index=False)
r.to_parquet(OUT / "ratings.parquet", index=False)
print(f"{len(a)} albums, {r.user.nunique()} users, {len(r)} ratings")
print(a.head(5).to_string())
