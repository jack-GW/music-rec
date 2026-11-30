# music-rec

A personal music recommender: learn one listener's taste from their
RateYourMusic ratings and find albums they would love but have not heard.

Status: early. See `src/musicrec/`.

## Layout
- `data/raw/` — your RYM export (`rym_export_YYYY-MM-DD.csv`), not committed
- `data/external/` — third-party datasets, not committed
- `src/musicrec/load.py` — export parser

## Setup
    pip install -e .
