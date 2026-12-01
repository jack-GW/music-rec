# music-rec

A music recommender that learns one listener's taste and finds songs they would love but
have not heard. It starts from a RateYourMusic export and keeps learning from every thumb
or rating given in its listening app.

Status: early but working end to end for one listener. Numbers below are from that listener
(1,011 RYM ratings).

## How it works

```
 your ratings / thumbs ─────────────┐
                                    ▼
 2.0M ratings from 10k listeners ─► hybrid model ─► item vectors ─► your taste vector ─► ranked catalogue ─► songs
 and 118 critics                    (tower over the name and         (fitted with a prior learned
 3.2B plays ─► listening model ───►  the listening vector             from other listeners, ms)
                                     + collaborative residual)
```

1. **Shared item model** (`src/musicrec/hybrid.py`). Every album gets a vector
   `q = tower(name, listening) + delta`. `name` is a frozen 8B-LLM embedding of
   `"Artist - Title (year kind)"`, `listening` is the item's vector in the listening-behaviour
   model below, and `delta` is a collaborative residual learned from that album's ratings.
   Trained on 1.9M Album of the Year user ratings plus 139k critic scores. The residual is
   randomly dropped in training, and so are the two tower inputs (the name 80% of the time, the
   listening vector 20%), so one tower can place anything from whatever is known about it: an
   album nobody has rated, a brand-new release with only a name, or any of the 9.1M albums and
   tracks that only the listening model knows.
2. **Per-listener model** (`src/musicrec/recommender.py`, `src/musicrec/prior.py`). A listener is
   a small weight vector over that space, refit from their feedback log in milliseconds. This is
   the continuous learning: each new signal rescoring the whole catalogue. The fit starts from a
   prior learned from thousands of other listeners (what a typical listener's vector is, and along
   which directions people really differ), so it needs no tuning per listener and gives sensible
   picks from the first rating. See the many-listener benchmark below for what that is worth.
3. **Feedback log** (`src/musicrec/feedback.py`). One append-only log per listener for
   every source: RYM ratings, app thumbs, app ratings. New sources only need an importer.
4. **The Crate** (`src/musicrec/app.py`). A local web app to audition songs with cover art
   and 30-second previews and rate them 1-10 (or thumbs). The queue is ordered by predicted
   enjoyment plus an uncertainty bonus, so it learns while it plays; a "Dig" dial sinks the
   well-known canon; **Teach mode** asks about well-known songs the model is least sure of,
   chosen one at a time by posterior variance, with the model's guess hidden.
5. **Catalogue.** 121k albums with community ratings plus 157k crawled from Deezer's
   related-artist graph and placed by the text tower alone, which is how releases newer than
   the rating data get recommended. All 278k are rescored in about a millisecond per verdict.
6. **Optional knowledge re-rank.** A frontier LLM reading the listener's ratings can score
   a shortlist. It is the single strongest predictor but costs tokens per listener, cannot be
   trained, and adds only about five points of explained variance over the collaborative
   model, so it is an opt-in toggle, not the core.

### Song level: the listening-behaviour space

Ratings data is album-level, so a second shared model is trained on listening behaviour
(ListenBrainz, about 3.2 billion listens; `scripts/modal_listenbrainz.py` turns the 263 GB
dump into listener x track and listener x album tables on Modal for about $2).
`src/musicrec/implicit.py` embeds albums **and** tracks in one space against the same
listener embeddings, so a taste vector fitted on album ratings scores individual songs.
On a 1.5% pilot slice: a vector fitted only on this listener's album ratings ranked 199
songs he had rated separately at Spearman 0.56, with 84% of its top tenth rated 8+.

Each pick is scored in every space that knows it (`src/musicrec/recommender.py`,
`src/musicrec/listen.py`); a verdict on a song is fitted against that song's own vector.
A song or album that only the listening model knows is scored half by the listening space and
half by the ratings model, through the ratings-space vector the tower gives it
(`data/models/lb/fused.npy`, one row per item of the listening model).
Feedback keys are resolved to rows of each space through `data/processed/links.csv`, so the
log itself never changes when a model or catalogue is replaced.

The full model (104,391 listeners, 2.7M albums, 6.4M tracks, 709M listener-item pairs, trained in
17 minutes on one GPU by `scripts/modal_lb_train.py`) knows 934 of this listener's 1,011 rated
releases. On held-out artists it scores about 0.48 on albums and 0.60 on songs, so it does not beat
the ratings model where both apply (0.66); its value is songs, recent releases and coverage.
Four retraining variants (popularity-weighted negatives at two mixes, a smaller embedding, and a
control) all landed at 0.43-0.47 on albums and 0.56-0.63 on songs, differences no larger than the
swing between epochs of a single run, so negative sampling was not the bottleneck.

Also tried, with honest results: audio embeddings trained against the collaborative signal
on 4,000 albums (0.17 alone, +0.01 on top of text), and a 32B frozen text model (0.49 versus
0.50 for the 8B one).

## What has been measured

Predicting held-out ratings for artists the model has never seen this listener rate
(artist-grouped 5-fold cross-validation, Spearman rank correlation):

| Predictor | Spearman | Needs |
|---|---|---|
| Audio embedding (CLAP, 30 s previews) | 0.13 | audio |
| 0.6B text embedding | 0.26 | name only |
| 8B LLM embedding, ridge | 0.44 | name only |
| Open 32B LLM reading the ratings in-context | 0.38 | name only |
| Hybrid tower, album never rated by anyone | 0.50 | name only |
| Same, with the 8B LLM fine-tuned on the ratings (LoRA) | 0.49 | name only |
| Same, fine-tuned, with genres in the text | 0.51 | name + genres |
| Community average rating | 0.65 | album has ratings |
| Collaborative filtering | 0.66 | album has ratings |
| Claude reading the ratings in-context | 0.70 | name only, API cost |
| Claude + collaborative, stacked | 0.72 | both |

Community consensus alone explains 45% of this listener's rating variance; the collaborative
model lifts that to 54%, Claude to 59%, both to 60%.

Fine-tuning the language model end to end (6,000 LoRA steps, `scripts/modal_finetune.py`) did not
beat the frozen embedding: training loss kept falling while held-out error bottomed out at step
2,000 and rose. At 2M ratings the limit is data, not adaptation.

Take-aways so far: what the world says about a record predicts taste far better than how
it sounds; collaborative data gets close to a frontier LLM for free where ratings exist;
the open problem is the long tail of albums nobody has rated, where the text tower is the
only signal.

### Many-listener benchmark

One person's ratings cannot tell two models apart: on about 700 albums anything under 0.04 is
noise. `scripts/bench_users.py` runs the same held-out-artist test over 1,500 Album of the Year
users that neither model has seen (the ratings model is retrained without them as
`hybrid_bench`). Scores are mean rank correlation per user, ± 0.005; differences between rows are
paired and good to about ± 0.002. All on the 85,764 albums both spaces know.

| How a listener's held-out artists are ranked | Listening model | Ratings model |
|---|---|---|
| Everyone else's average rating, no personalisation | 0.633 | 0.633 |
| Taste vector by ridge regression (the app's first fit) | 0.475 | 0.601 |
| Taste vector with a prior learned from 3,000 other users (the app's fit now) | 0.545 | 0.648 |
| Same, with the crowd's average as an extra input (not in the app) | 0.657 | 0.654 |

Blending the two spaces 0.8 / 0.2, as the app does where both know a release, scores 0.654.

What this shows:

- The bar is the crowd's average, and it is high. Most of what looked like "predicting taste"
  was predicting consensus; the personal part is worth about +0.02 on top.
- How a listener is fitted matters more than anything tried on the item models. Replacing the
  per-user ridge with a prior over taste vectors learned from other users (fitted by EM,
  `src/musicrec/prior.py`) adds 0.05 to 0.07 with no retraining.
- One listener's ratings of the same artist move together, so they say less about the listener
  than their number suggests. Listeners held out of the prior's fit decide by how much: in the
  listening space three ratings count as one independent one, which is worth 0.012 of the gain.
- Predictions come out calibrated (a predicted gap between two albums is, on average, the gap
  that materialises: slope 0.97 to 0.98), except at the very top, where a linear model overshoots
  a bounded rating scale. The highest 3% of listening-space predictions promised 1.01 of a
  user's spread above their average and delivered 0.80. A curve from predicted to realised
  rating, measured on the same held-out listeners, brings the promise down to 0.93. It does
  nothing for the ratings space (1.17 promised, 1.03 delivered), because every listener
  available to measure it on was in that model's training data.
- The listening space does contain the crowd's opinion: one linear map from its vectors predicts
  an album's average rating on unseen artists at 0.76. A single listener's few hundred ratings
  are just too few to find that direction alone, which is what the learned prior supplies.
- Mapping listening vectors into the ratings space is no better than using them directly.

The same fit on this listener's own ratings (`scripts/eval_listen.py`, differences within his
noise): listening space 0.44 to 0.48 on albums and 0.58 to 0.60 on songs, ratings space 0.64 to
0.66.

### More listeners did not help; giving the ratings model the listening vector did

**More listening data.** MLHD+ (Last.fm histories, 2005-2013; `scripts/modal_mlhd.py`) adds 594,415
listeners and 20.5 billion plays to ListenBrainz's 104k listeners: 5.5 billion listener-item pairs
instead of 0.7 billion. The same listening model retrained on both (`scripts/modal_lb_train.py`, tag
`lbmlhd`) is slightly worse on the benchmark, and worst exactly where the new data is:

| Listening model, learned prior | All albums | Released to 2013 | 2014 on |
|---|---|---|---|
| ListenBrainz only (installed) | 0.545 | 0.432 | 0.534 |
| ListenBrainz + MLHD+ | 0.539 | 0.417 | 0.530 |

What people played together on Last.fm a decade ago says less about these raters' taste than
ListenBrainz does; listener count was not the limit. The plays are kept in order on the volume
(`mlhd/events/`) for sequence models.

**Fusion** (`scripts/modal_fusion.py`). The ratings model's tower used to see only an item's name.
Given the item's listening vector as well, it places albums better whether or not they have
ratings. Same 1,500 held-out listeners; the unrated test removes a fifth of all artists from
training and asks about their 17,003 albums that have listeners:

| | Name-only tower (before) | Fused tower (installed) |
|---|---|---|
| Rated albums, ratings model alone | 0.646 | 0.658 |
| Rated albums, blended with the listening space as the app does | 0.653 | 0.660 |
| Unrated albums: ratings model alone | 0.449 | 0.570 |
| Unrated albums: averaged with the listening space | 0.543 | 0.570 |
| Unrated, only listeners known (every song): tower alone / averaged | - / 0.531 | 0.551 / 0.554 |

The 0.531 is the listening space on its own, which is how such items were scored before. Hiding the
name less often in training (30%) scores 0.660 on rated albums but 0.545 on listeners-only items;
since songs are listeners-only, the 80% setting is installed. On this listener's 171 separately
rated songs the fused path scores 0.62 against 0.60, and 82% of its top tenth are songs he rated
8 or higher against 59%. `scripts/modal_bench.py` is the benchmark on Modal (the laptop version
stalls when the laptop sleeps).

## Run it

```
pip install -e .
python scripts/import_rym.py --export path/to/your-rym-export.csv   # your ratings -> feedback log
python scripts/import_spotify.py path/to/spotify_export_folder        # optional: extended streaming history
python scripts/build_queue.py                                       # score the catalogue, pick songs
python -m musicrec.app                                              # open http://localhost:8096
```

Training the shared model needs the rating data (not redistributed here, see below) and the
album embeddings (`scripts/modal_llm_embed.py`, a few minutes on one GPU):

```
python scripts/prep_aoty.py && python scripts/prep_critics.py
python scripts/train_hybrid.py --tag prod        # name-only ratings model, ~8 minutes on an M-series laptop
python scripts/learn_prior.py                    # the prior over taste vectors, ~1 minute; rerun after any retraining
# or, with the listening model on Modal, the fused ratings model the app now uses (a minute on one GPU):
modal deploy scripts/modal_fusion.py             # then spawn `produce`, and
python scripts/install_fused.py                  # fetch it, place every item, relearn the priors
python scripts/eval_hybrid.py --tag eval         # after training with --holdout
```

## Data

Committed: the author's own RYM export (`data/raw/`).
Not committed (`data/external/`, gitignored): third-party datasets used for training,
each fetched from a public repository. The main ones are Album of the Year user ratings
(github.com/yodyamahesa/albumoftheyear), Metacritic per-publication scores
(github.com/gfrt0/metacritic), Pitchfork reviews (github.com/moussmo/Pitchfork-album-reviews-dataset),
Robert Christgau grades and Anthony Fantano scores. Usernames are replaced with integer ids
during preparation. Previews and cover art come from Deezer's public API.

## Layout

- `src/musicrec/` — `load` (RYM export), `deezer` (matching, previews), `catalog` (SQLite catalogue),
  `match` (cross-catalogue matching), `cf` (matrix factorisation), `hybrid` (shared model),
  `prior` (what listeners look like as a population, and the fit of one listener given that),
  `recommender` (per-listener model), `listen` (listening-behaviour space), `feedback` (event log),
  `audio` (CLAP), `app` (The Crate)
- `scripts/` — data preparation, training, evaluation, Modal GPU jobs, queue building, crawler
