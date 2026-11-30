"""Load a RateYourMusic profile export into a tidy DataFrame."""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

_COLS = {
    "RYM Album": "rym_id",
    "First Name": "first",
    "Last Name": "last",
    "First Name localized": "first_loc",
    "Last Name localized": "last_loc",
    "Title": "title",
    "Release_Date": "year",
    "Rating": "rating",
    "Ownership": "ownership",
    "Purchase Date": "purchase_date",
    "Media Type": "media",
    "Review": "review",
    "Review Title": "review_title",
}


def _join(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a.fillna("") + " " + b.fillna("")).str.strip()


def latest_export() -> Path:
    files = sorted(RAW.glob("rym_export_*.csv"))
    if not files:
        raise FileNotFoundError(f"no rym_export_*.csv in {RAW}")
    return files[-1]


def load_ratings(path: Path | None = None, rated_only: bool = True) -> pd.DataFrame:
    """One row per catalogued release.

    `artist` is the name as written on RYM (may be non-Latin); `artist_latin`
    is the localized/romanized name when RYM has one, else the same as `artist`.
    Ratings are RYM's 1-10 half-star scale (10 = 5.0 stars); 0 means unrated.
    """
    path = path or latest_export()
    df = pd.read_csv(path, dtype=str, keep_default_na=False, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=_COLS)
    for c in ("first", "last", "first_loc", "last_loc", "title"):
        df[c] = df[c].map(html.unescape)

    df["artist"] = _join(df["first"], df["last"])
    loc = _join(df["first_loc"], df["last_loc"])
    df["artist_latin"] = loc.where(loc != "", df["artist"])
    df["rym_id"] = df["rym_id"].astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0).astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["review"] = df["review"].str.strip()

    out = df[
        ["rym_id", "artist", "artist_latin", "title", "year", "rating", "ownership", "review"]
    ]
    if rated_only:
        out = out[out["rating"] > 0]
    return out.reset_index(drop=True)


if __name__ == "__main__":
    r = load_ratings()
    print(r.head(10).to_string())
    print(len(r), "rated releases")
