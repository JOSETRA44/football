# Football Predictor

A high-precision football match outcome prediction engine built on 12.8 GB of historical event data from StatsBomb, live fixture data from Sportmonks API v3, and a calibrated XGBoost + LightGBM ensemble.

---

## Overview

The system ingests granular tactical event data (shots, passes, carries, xG) from over 4,235 matches across 25+ competitions (1958–2025), engineers 32 predictive features, and outputs calibrated probability distributions for 1X2 outcomes — with optional expected value calculation against bookmaker odds.

**Validation performance (1,060 out-of-sample matches, 2023–2025):**

| Metric | Score | Benchmark |
|---|---|---|
| Brier Score | **0.1858** | < 0.22 (human expert) |
| Accuracy | **55.6%** | 33% (random), ~45% (naive) |
| Log-Loss | **0.9446** | — |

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
   ┌───────────▼──────────┐        ┌─────────────▼──────────┐
   │  Ensemble model       │        │  Feature pipeline       │
   │  XGBoost + LightGBM   │        │  ELO · Form · H2H · xG │
   │  + LogReg meta-learner│        │  (src/features/)        │
   └───────────────────────┘        └──────────┬─────────────┘
                                               │
                              ┌────────────────┴──────────────────┐
                              │                                   │
               ┌──────────────▼──────────┐      ┌────────────────▼──────────┐
               │  DuckDB  (historical)    │      │  Sportmonks API v3 (live) │
               │  data/db/football.duckdb│      │  src/data/sportmonks/     │
               └─────────────┬───────────┘      └───────────────────────────┘
                             │
               ┌─────────────▼───────────┐
               │  StatsBomb Parquets      │
               │  data/features/*.parquet │
               └─────────────────────────┘
```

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
| Live data | **Sportmonks API v3** | Fixtures, odds, livescores |
| HTTP client | **httpx + tenacity** | Token-bucket rate limiting, exponential backoff |
| Historical data | **StatsBomb open-data** | 4,235 matches, 25+ competitions, full event streams |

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
│   │   ├── ensemble.py          # Stacking ensemble
│   │   └── evaluate.py          # Brier, log-loss, simulated ROI
│   ├── prediction/
│   │   └── predictor.py         # Real-time feature computation + inference
│   └── api/
│       └── main.py              # FastAPI endpoints
├── scripts/
│   ├── 01_etl_statsbomb.py      # One-time historical ETL
│   ├── 02_feature_engineering.py
│   ├── 03_train_models.py
│   ├── 04_sync_sportmonks.py    # Upcoming fixtures + predictions
│   └── 05_backtest.py           # Out-of-sample evaluation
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
# Full ETL including 12.8 GB of event files (slow but required for xG features)
.venv\Scripts\python scripts/01_etl_statsbomb.py

# Fast mode: skip events, use only match-level data (Brier ~0.19)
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
| xG (requires events) | `xg_home`, `xg_away`, `shots_on_target_home` |
| Head-to-head | `h2h_home_wins`, `h2h_home_win_pct`, `h2h_total` |
| Rest days | `days_rest_home`, `days_rest_away` |

### Step 3 — Train Models (~10 seconds)

Temporal split: train ≤ 2022, validate 2023–2025.

```bash
.venv\Scripts\python scripts/03_train_models.py
```

**Output**: `data/models/xgboost.joblib`, `lightgbm.joblib`, `ensemble.joblib`

### Step 4 — Live Predictions via Sportmonks

```bash
# Fetch upcoming fixtures for Premier League (id=8) and La Liga (id=564)
.venv\Scripts\python scripts/04_sync_sportmonks.py --days 7 --leagues 8,564
```

### Step 5 — Backtesting

```bash
.venv\Scripts\python scripts/05_backtest.py
```

---

## API Server

```bash
.venv\Scripts\python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive docs available at `http://localhost:8000/docs`

### Endpoints

#### `GET /health`
```json
{ "status": "ok", "model_loaded": true }
```

#### `GET /predict/teams?home_id=217&away_id=220&home_name=Barcelona&away_name=Real+Madrid`

Predict using StatsBomb team IDs.

```json
{
  "fixture_id": null,
  "home_team": "Barcelona",
  "away_team": "Real Madrid",
  "probabilities": {
    "home_win": 0.2337,
    "draw":     0.2435,
    "away_win": 0.5228
  },
  "expected_value": {
    "home": null,
    "draw": null,
    "away": null
  },
  "implied_market_probs": null
}
```

#### `GET /predict/{fixture_id}`

Predict a Sportmonks fixture. Fetches teams and odds automatically, computes EV against market.

```json
{
  "fixture_id": 19123456,
  "home_team": "Arsenal",
  "away_team": "Chelsea",
  "probabilities": { "home_win": 0.48, "draw": 0.25, "away_win": 0.27 },
  "expected_value": { "home": 0.12, "draw": -0.08, "away": -0.19 },
  "implied_market_probs": { "home": 0.43, "draw": 0.27, "away": 0.30 }
}
```

#### `GET /upcoming?league_ids=8,564&days=3`

All upcoming fixtures with predictions. Returns a list of prediction objects.

---

## Features in Detail

### ELO Rating System
- Initial rating: 1500 for all teams
- K-factor: 40 (first 10 matches of a season), 20 (thereafter)
- Home advantage: +100 ELO points in expected score calculation
- Ratings computed sequentially, chronologically — no leakage

### xG (Expected Goals)
- Source: `shot.statsbomb_xg` field from StatsBomb event data
- Aggregated per match per team as `xg_home` / `xg_away`
- Requires running the full ETL (without `--skip-events`)
- Falls back to 0.0 if event Parquets are not available

### Rolling Form
- Windows: last 5 and last 10 matches per team
- Metrics: avg points, avg goals scored/conceded, avg xG
- Uses `shift(1)` before the rolling window — no same-match leakage

### Ensemble Model
```
XGBoost  ─┐
           ├─► probabilities ─► LogisticRegression (meta) ─► final P(1X2)
LightGBM ─┘
```
Both base models calibrated with Isotonic Regression before stacking.

---

## Data Sources

| Source | Coverage | Size |
|---|---|---|
| [StatsBomb Open Data](https://github.com/statsbomb/open-data) | 4,235 matches, 25+ competitions, 1958–2025 | 12.8 GB (events) |
| [Sportmonks API v3](https://www.sportmonks.com) | Live fixtures, odds, statistics | API (requires token) |

---

## Roadmap

- [ ] Run full events ETL to enable real xG features (expected +2–3% accuracy gain)
- [ ] Integrate Sportmonks historical odds for realistic ROI backtesting
- [ ] Add PPDA (Passes Allowed Per Defensive Action) as a pressing intensity feature
- [ ] Add player-level features: key player absence impact via lineup data
- [ ] SHAP explainability endpoint: `GET /explain/{fixture_id}`
- [ ] Redis cache layer for live feature store
