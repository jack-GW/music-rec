"""Add professional critics to the rating matrix as extra raters.

Each publication (132 from Metacritic, plus Pitchfork, Robert Christgau and Anthony Fantano) becomes
one "user". Albums are matched to the Album of the Year catalogue by artist and title.
Output: data/external/critics/ratings.parquet (critic, item, rating on 0-100).
"""
import json

import pandas as pd

from musicrec.load import ROOT
from musicrec.match import Index

EXT = ROOT / "data/external"
A = pd.read_parquet(EXT / "aoty/albums.parquet")
ix = Index(A.artist, A.title, A.item)
parts = []

m = pd.read_csv(EXT / "metacritic_gfrt0/mc_critic_reviews.csv", encoding="latin-1", usecols=["recordname", "recordauthor", "critic", "score"])
parts.append(pd.DataFrame({"critic": "mc:" + m.critic.astype(str), "artist": m.recordauthor, "title": m.recordname, "rating": pd.to_numeric(m.score, errors="coerce")}))

p = pd.read_csv(EXT / "pitchfork_moussmo/pitchfork_album_reviews.csv", usecols=["album_name", "artist", "score"])
parts.append(pd.DataFrame({"critic": "pitchfork-full", "artist": p.artist, "title": p.album_name, "rating": pd.to_numeric(p.score, errors="coerce") * 10}))

GRADE = {"A+": 100, "A": 92, "A-": 85, "***": 80, "B+": 78, "**": 74, "*": 70, "B": 65, "N": 60, "B-": 55,
         "C+": 48, "C": 40, "C-": 32, "D+": 25, "D": 18, "D-": 12, "E+": 8, "E": 5, "E-": 2, "X": 20}
c = pd.read_csv(EXT / "christgau_bjason/rc.csv")
parts.append(pd.DataFrame({"critic": "christgau", "artist": c.artist, "title": c.album, "rating": c["rank"].map(GRADE)}))

f = pd.DataFrame(json.load(open(EXT / "fantano_fantanosort/result.json")).values())
parts.append(pd.DataFrame({"critic": "fantano", "artist": f.artist, "title": f.album, "rating": pd.to_numeric(f.flatscore, errors="coerce") * 10}))

r = pd.concat(parts, ignore_index=True).dropna()
pairs = r[["artist", "title"]].drop_duplicates()
pairs["item"] = [ix.find(str(a), str(t)) for a, t in zip(pairs.artist, pairs.title)]
r = r.merge(pairs, on=["artist", "title"])
print(f"{len(r)} critic scores; matched to AOTY: {r['item'].notna().mean():.0%}")
r = r.dropna(subset=["item"]).astype({"item": int}).groupby(["critic", "item"], as_index=False)["rating"].mean()
n = r.critic.map(r.critic.value_counts())
r = r[n >= 40]
(EXT / "critics").mkdir(exist_ok=True)
r.to_parquet(EXT / "critics/ratings.parquet", index=False)
print(f"kept {len(r)} scores from {r.critic.nunique()} critics over {r['item'].nunique()} albums")
print(r.critic.value_counts().head(8).to_dict())
