# Football Predictor

A football match outcome (1X2) prediction engine built on StatsBomb open data (match level). The API serves the model adopted by a pre-registered out-of-sample evaluation: a **multinomial logistic regression on the pre-match ELO difference (ELO-logit)**. An XGBoost + LightGBM ensemble over ELO / form / head-to-head features was evaluated too and lost; it is kept only as an evaluation candidate. A Sportmonks API v3 client (requires a token; not evaluated) only lists fixtures.

---

## Overview

The system builds pre-match features (ELO, rolling and EWMA form, head-to-head, rest days) from historical StatsBomb matches and outputs probability distributions for 1X2 outcomes.

### Measured out-of-sample performance

Measured under a rule written and committed **before** measuring: [`docs/evaluacion-regla-sellada.md`](docs/evaluacion-regla-sellada.md). Reproducible run: [GitHub Actions run 51736293611](https://github.com/JOSETRA44/football/actions/runs/51736293611) (artifact `sealed-evaluation-results`: `metrics.json`, `metrics.md` with calibration tables, `test_predictions.csv`).

- Data: StatsBomb open-data, pinned commit `4b73468`, match files only: 3,961 matches with a score.
- Split: train ≤ 2021-12-31 (n=2,708) · validation 2022 (n=193, stacking meta-learner only) · **test 2023-01-01 → 2025-07-27 (n=1,060)**.
- Brier = mean over the 3 classes, `(1/N) Σ_i (1/3) Σ_k (p_ik − o_ik)²` (multiply by 3 for the 0–2 "sum" form).

| Model (test, n=1,060) | Brier | Log-loss | Accuracy | ECE (mean of classes) |
|---|---|---|---|---|
| Uniform 1/3 | 0.2222 | 1.0986 | 43.0% | 0.0832 |
| Naive: class frequencies ≤ 2022 (**baseline**) | 0.2146 | 1.0618 | 43.0% | 0.0285 |
| **ELO-logit** (logistic regression on ELO difference) — **adopted** | **0.1879** | **0.9539** | **56.0%** | 0.0425 |
| XGBoost + LightGBM stacking ensemble, leakage fixed | 0.1929 | 0.9771 | 54.0% | 0.0480 |

Paired bootstrap of ΔBrier (2,000 resamples, seed 42): ELO-logit vs baseline −0.0266 [−0.0318, −0.0216]; ensemble vs baseline −0.0216 [−0.0259, −0.0172]; **ensemble vs ELO-logit +0.0050 [+0.0018, +0.0082]** — the ensemble is significantly *worse* than the one-feature ELO model. Per the pre-registered rule, the adopted model is the ELO-logit, and it is what the [API](#api-server) serves (parity with the evaluation is checked in CI, see [Serving parity](#serving-parity)).

**About the figures previously shown here** (Brier 0.1858, accuracy 55.6%, log-loss 0.9446 on 1,060 matches): **not reproduced**. The test set is the same size (1,060), but in the original procedure the stacking meta-learner was fitted on the same 2023–2025 matches it was scored on, and the feature list included statistics of the match being predicted (xG, shots) and a season-progress feature computed from future matchweeks. Re-running that original procedure as-is on match-level data gives Brier 0.1881 / accuracy 55.4% / log-loss 0.9564 (diagnostic only, leaky). With the leakage removed the ensemble gives 0.1929 / 54.0% / 0.9771.

### Limits

- Coverage is whatever StatsBomb publishes, which is heavily selected: e.g. La Liga seasons with only Barcelona matches, Bundesliga 2023/24 with only Leverkusen matches, plus international tournaments and women's leagues. The test set (2023–2025, n=1,060) is 771 women's club-league matches (WSL, Frauen-Bundesliga, Liga F, Serie A Women, NWSL), 95 women's tournament matches, 135 men's tournament matches (AFCON, Copa América, Euro) and 59 men's club matches (Leverkusen's Bundesliga, PSG's Ligue 1, MLS). Results do not transfer to "any league".
- Home advantage is applied even at neutral tournament venues; calibration tables show the models over-predict home wins in the middle deciles.
- Labels use the final score published by StatsBomb (includes extra time in knockout games), not always the 90-minute 1X2.
- No market (bookmaker) baseline: no public odds file covers this test set without credentials.
- xG-based features, the score model (`scripts/06_train_score_model.py`) and the live Sportmonks path were not evaluated, and none of them is served.
- The model has one input (ELO difference): no lineups, injuries, venue or competition context.
- The API refuses teams without earlier matches (HTTP 422): 66 of the 1,060 test matches would have been refused.
- Betting / expected value are out of scope; the former ROI simulation (against fictitious uniform odds) and the API's expected-value fields were removed.

---

---

## Architecture

```
                      ┌──────────────────────────────────────┐
                      │           FastAPI  :8000              │
                      └──────────────────┬───────────────────┘
                                         │
                      ┌──────────────────▼───────────────────┐
                      │        Predictor (src/prediction)     │
                      └───────┬──────────────────────────────┘
                              │
               ┌──────────────┴──────────────────┐
               │                                 │
   ┌───────────▼──────────────────┐   ┌───────────▼────────────────────┐
   │  ELO-logit (served)           │   │  ELO replay (src/features/elo) │
   │  models/elo_logit_sealed.json │   │  matches before `as_of` only   │
   └───────────────────────────────┘   └───────────┬────────────────────┘
                                                   │
                                     ┌─────────────▼─────────────┐
                                     │  StatsBomb match files     │
                                     │  open-data/data/matches/   │
                                     └───────────────────────────┘
```

The training / evaluation side (`scripts/02`–`03`, `07`) additionally builds form, H2H and rest features, the ensemble, and DuckDB / Parquet intermediates; the API uses none of them.

**Pattern**: Modular monolith. Clear layer separation (data → features → models → API) with no cross-layer imports. Can be decomposed into microservices if scale requires it.

---

## Stack

| Layer | Technology | Why |
|---|---|---|
| Data processing | **Polars** | Rust-backed columnar engine; 10–100x faster than Pandas for 12 GB JSON |
| Analytics DB | **DuckDB** | Embedded OLAP, reads Parquet natively, zero server setup |
| Storage format | **Parquet / zstd** | Columnar, compressed, selective column reads |
| ML | **XGBoost + LightGBM** | SOTA on tabular data; calibrated with Isotonic Regression |
| Ensemble | **LogisticRegression** (meta-learner) | Stacks base model probabilities |
| API | **FastAPI** | Async, typed, OpenAPI docs out of the box |
| Live data | **Sportmonks API v3** | Fixture listing only (not used for predictions) |
| HTTP client | **httpx + tenacity** | Token-bucket rate limiting, exponential backoff |
| Historical data | **StatsBomb open-data** | match-level data (events optional) |

---

## Project Structure

```
football/
├── src/
│   ├── data/
│   │   ├── statsbomb/
│   │   │   └── loader.py        # JSON → Polars with explicit schemas
│   │   ├── sportmonks/
│   │   │   ├── client.py        # HTTP client + token-bucket rate limiter
│   │   │   ├── endpoints.py     # Fixtures, livescores, odds
│   │   │   └── sync.py          # Bulk + incremental sync strategy
│   │   └── db/
│   │       └── duckdb.py        # Connection factory + schema init
│   ├── features/
│   │   ├── elo.py               # Dynamic ELO with adaptive K
│   │   ├── xg.py                # xG aggregation from event Parquets
│   │   ├── form.py              # Rolling form (5 / 10 match windows)
│   │   ├── h2h.py               # Head-to-head history
│   │   └── pipeline.py          # Orchestrates all features → training_set.parquet
│   ├── models/
│   │   ├── train.py             # Temporal train/val split, calibration
│   │   ├── ensemble.py          # Stacking ensemble (evaluation candidate, not served)
│   │   ├── elo_logit.py         # ELO-logit: adopted and served model
│   │   └── evaluate.py          # Metric printout (definitions in src/evaluation/metrics.py)
│   ├── prediction/
│   │   └── predictor.py         # Served predictor: ELO before `as_of` → ELO-logit
│   └── api/
│       └── main.py              # FastAPI endpoints
├── scripts/
│   ├── 01_etl_statsbomb.py      # One-time historical ETL
│   ├── 02_feature_engineering.py
│   ├── 03_train_models.py
│   ├── 04_sync_sportmonks.py    # Upcoming fixtures + predictions
│   ├── 05_backtest.py           # Out-of-sample evaluation
│   ├── 07_sealed_evaluation.py  # Sealed evaluation (rule in docs/)
│   └── 08_serving_parity.py     # Served predictor vs sealed evaluation
├── models/elo_logit_sealed.json # Served model parameters (fit ≤ 2022, exported by 07)
├── data/
│   ├── db/football.duckdb       # DuckDB database (gitignored)
│   ├── features/*.parquet       # Computed features (gitignored)
│   └── models/*.joblib          # Trained model artifacts (gitignored)
├── open-data/                   # StatsBomb raw data (gitignored)
├── config.py                    # Central config: paths, ELO params, model settings
└── requirements.txt
```

---

## Setup

**Requirements**: Python 3.12+, ~15 GB free disk space (StatsBomb events), ~4 GB RAM.

```bash
# 1. Clone and enter the project
git clone <repo-url> && cd football

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure credentials
# Edit .env and set:
#   SPORTMONKS_API_TOKEN=your_token_here
```

---

## Running the Pipeline

The pipeline is numbered 01–05. Run them in order.

### Step 1 — Historical ETL (one-time, ~5–90 min depending on hardware)

Loads StatsBomb JSON into DuckDB and writes event Parquets.

```bash
# Full ETL including the event files (several GB, slow; needed only for xG form features)
.venv\Scripts\python scripts/01_etl_statsbomb.py

# Fast mode: skip events, use only match-level data (this is what the measured evaluation uses)
.venv\Scripts\python scripts/01_etl_statsbomb.py --skip-events
```

**Output**:
- `data/db/football.duckdb` — competitions, matches, lineups tables
- `data/features/matches_flat.parquet`
- `data/features/events_comp_*.parquet` — one file per competition

### Step 2 — Feature Engineering (~30 seconds)

```bash
.venv\Scripts\python scripts/02_feature_engineering.py
```

**Output**: `data/features/training_set.parquet` (3,961 rows × 53 columns)

**Features computed**:

| Feature group | Examples |
|---|---|
| ELO | `elo_home_pre`, `elo_away_pre`, `elo_diff_pre` |
| Rolling form | `form_pts_5_home`, `form_gf_10_away`, `form_xgf_5_home` |
| xG of the match itself (requires events) | `xg_home`, `xg_away`, `shots_on_target_home` — **not model inputs** (same-match leakage); only used shifted inside rolling form |
| Head-to-head | `h2h_home_wins`, `h2h_home_win_pct`, `h2h_total` |
| Rest days | `days_rest_home`, `days_rest_away` |

### Step 3 — Train Models (~10 seconds)

Sealed temporal split: base models on ≤ 2021, stacking meta-learner on 2022, metrics on 2023–2025 (`src/evaluation/split.py`).

```bash
.venv\Scripts\python scripts/03_train_models.py
```

**Output**: `data/models/xgboost.joblib`, `lightgbm.joblib`, `ensemble.joblib`

### Step 4 — Sportmonks fixture listing (optional)

```bash
# List upcoming fixtures for Premier League (id=8) and La Liga (id=564); requires SPORTMONKS_API_TOKEN
.venv\Scripts\python scripts/04_sync_sportmonks.py --days 7 --leagues 8,564
```

It does not predict: Sportmonks team IDs are not StatsBomb team IDs and the repository has no mapping between them.

### Step 5 — Backtesting

```bash
.venv\Scripts\python scripts/05_backtest.py
```

### Reference evaluation (sealed rule)

Runs in GitHub Actions (`.github/workflows/evaluate.yml`) on every PR / push to `main`; it downloads the pinned StatsBomb commit (not stored in this repo), runs the tests and uploads the metrics artifact. Locally:

```bash
pip install -r requirements-eval.txt
python -m pytest tests
python scripts/07_sealed_evaluation.py --data-dir open-data/data --out results/
```

---

## API Server

The API serves **only** the adopted ELO-logit (fit on matches ≤ 2022-12-31, parameters in `models/elo_logit_sealed.json`, exported by the sealed evaluation run). It needs the StatsBomb match files (match level only, the same pinned commit as the evaluation; not stored in this repo):

```bash
git init -q open-data && cd open-data
git remote add origin https://github.com/statsbomb/open-data.git
git config core.sparseCheckout true
printf 'data/competitions.json\ndata/matches/\nLICENSE.pdf\n' > .git/info/sparse-checkout
git fetch -q --depth 1 --filter=blob:none origin 4b73468fc5b0f1950f9f66fada70ad3a4f9327cb && git checkout -q FETCH_HEAD
cd ..
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Environment: `STATSBOMB_DATA_DIR` (default `open-data/data`), `ELO_LOGIT_MODEL_PATH` (default `models/elo_logit_sealed.json`). If the data or the model file is missing the API still starts, `/health` reports `model_loaded: false` with the reason, and prediction endpoints return 503. Interactive docs: `http://localhost:8000/docs`.

### How a prediction is made

1. Take the completed matches in the loaded data dated **strictly before** `as_of` (default: today). Only their final scores are used: no xG, shots, lineups or any statistic of the match being predicted, nothing on/after `as_of`.
2. Replay them with the same ELO code used for the evaluation features (`src/features/elo.py`: start 1500, K 40/20, +100 home advantage, 20% regression toward 1500 at each team's first match of a calendar year).
3. Feed the pre-match ELO difference (home − away) to the ELO-logit. Probabilities are returned unrounded.

Ratings only move with matches present in the StatsBomb data, which is a selected subset: `ratings_through` says which date the ratings reflect. For a date far after it, the ratings are stale.

### Teams without ELO history

If either team has **no completed match before `as_of`** in the loaded data, the API returns **HTTP 422** (`"error": "no_elo_history"`, with the team IDs) and no probabilities. It does not fall back to the initial rating of 1500, because an ID without history is as likely to be a typo or an ID from another provider as a genuinely new team. Note that the sealed evaluation did score such teams at 1500 (they are part of its 1,060 test matches); the parity check reports how many test matches the API refuses for this reason.

### Endpoints

#### `GET /health`
```json
{ "status": "ok", "model_loaded": true, "model": "elo_logit", "data_last_match_date": "2025-07-27", "load_error": null }
```

#### `GET /model`
Model parameters and provenance (fit period, open-data commit, evaluation run, test metrics) and the declared limits.

#### `GET /teams`
StatsBomb team IDs in the loaded data, with number of matches and last match date.

#### `GET /predict/teams?home_id=<id>&away_id=<id>[&as_of=YYYY-MM-DD]`

Response shape (the `<…>` are placeholders, not real output):

```json
{
  "home_team": { "id": <int>, "name": "<str>", "elo_pre": <float>, "matches_before": <int> },
  "away_team": { "id": <int>, "name": "<str>", "elo_pre": <float>, "matches_before": <int> },
  "as_of": "<date>",
  "ratings_through": "<date of last match used>",
  "elo_diff_pre": <float>,
  "probabilities": { "home_win": <float>, "draw": <float>, "away_win": <float> },
  "model": { "name": "elo_logit", "fit_period": "<= 2022-12-31", "open_data_commit": "4b73468…", "run_url": "…", "test_metrics": { … } }
}
```

Errors: 422 `no_elo_history` (see above) or `invalid_request` (same team twice), 503 if the model/data are not loaded.

The former `GET /predict/{fixture_id}` and `GET /upcoming` (Sportmonks fixtures) were removed: Sportmonks team IDs are not StatsBomb IDs, so they were being rated as unknown teams; and the expected-value / market fields are out of scope.

### Serving parity

`scripts/08_serving_parity.py` runs in GitHub Actions (job `serving-parity`) on the pinned data: for every test match of the sealed evaluation it calls the served predictor as the API does (teams + `as_of` = match date) and compares with the probabilities of the sealed run 51736293611 (`tests/fixtures/sealed_run_51736293611_c1_test_predictions.csv`, only `match_id` + C1 probabilities) and with the current run. It also checks that the served parameters equal a fresh fit with the sealed procedure.

Result ([run 51789160745](https://github.com/JOSETRA44/football/actions/runs/51789160745), artifact `serving-parity`): **PASS**. Served parameters vs fresh fit: max |Δ| 5.6e-17. Of the 1,060 test matches, **994 are served** with max |Δ probability| 1.1e-16 vs the sealed run (identical `elo_diff_pre`); **66 are refused with 422** because at least one team had no earlier match in the data (the evaluation scored them at ELO 1500). On those 994 matches the evaluated C1 probabilities give Brier 0.1881, log-loss 0.9548, accuracy 55.9% (descriptive; the adopted figures remain the full-test ones above).

---

## Features in Detail

### ELO Rating System
- Initial rating: 1500 for all teams
- K-factor: 40 (first 10 matches of a season), 20 (thereafter)
- Home advantage: +100 ELO points in expected score calculation
- Ratings computed sequentially, chronologically; the pre-match rating is stored before the update (covered by `tests/test_no_leakage.py`)

### xG (Expected Goals)
- Source: `shot.statsbomb_xg` field from StatsBomb event data
- Aggregated per match per team as `xg_home` / `xg_away`
- Requires running the full ETL (without `--skip-events`)
- Falls back to 0.0 if event Parquets are not available

### Rolling Form
- Windows: last 5 and last 10 matches per team
- Metrics: avg points, avg goals scored/conceded, avg xG
- Uses `shift(1)` before the rolling window, so only previous matches count (covered by `tests/test_no_leakage.py`)

### Ensemble Model
```
XGBoost  ─┐
           ├─► probabilities ─► LogisticRegression (meta) ─► final P(1X2)
LightGBM ─┘
```
Both base models calibrated with Isotonic Regression (5-fold, inside the training period) before stacking; the meta-learner is fitted on the 2022 validation split only. Measured out of sample it is worse than the ELO-logit (see above), so it is **not served**.

---

## Data Sources

| Source | Coverage | Size |
|---|---|---|
| [StatsBomb Open Data](https://github.com/statsbomb/open-data) | 3,961 matches with score at commit `4b73468` (1958–2025, heavily selected subsets) | match files only for the evaluation; events optional. Use subject to the StatsBomb public data licence (attribution, data not redistributed here) |
| [Sportmonks API v3](https://www.sportmonks.com) | Live fixtures, odds, statistics | API (requires token) |

---

## Roadmap

- [x] Serve the adopted ELO-logit model from the API (parity checked in CI)
- [ ] StatsBomb ↔ Sportmonks team-ID mapping (needed before predicting live fixtures)
- [ ] Evaluate pre-match (shifted) xG form features under the sealed rule
- [ ] Neutral-venue flag for tournaments
- [ ] Add PPDA (Passes Allowed Per Defensive Action) as a pressing intensity feature
- [ ] Add player-level features: key player absence impact via lineup data
- [ ] SHAP explainability endpoint: `GET /explain/{fixture_id}`
- [ ] Redis cache layer for live feature store
