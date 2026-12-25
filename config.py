from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
STATSBOMB_DIR = Path(os.getenv("STATSBOMB_DATA_DIR", ROOT / "open-data" / "data"))
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "db" / "football.duckdb"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = DATA_DIR / "models"

# ── Sportmonks API ─────────────────────────────────────────────────────────────
SPORTMONKS_TOKEN = os.getenv("SPORTMONKS_API_TOKEN", "")
SPORTMONKS_BASE_URL = "https://api.sportmonks.com/v3/football"
SPORTMONKS_RATE_LIMIT = 60  # requests per minute

# ── ETL ────────────────────────────────────────────────────────────────────────
ETL_WORKERS = 4          # parallel threads for event JSON processing
ETL_BATCH_SIZE = 100     # match files per batch

# ── ELO ────────────────────────────────────────────────────────────────────────
ELO_INITIAL = 1500
ELO_K_EARLY = 40        # first 10 matches of season
ELO_K_LATE = 20         # rest of season
ELO_HOME_ADVANTAGE = 100

# ── Feature Engineering ────────────────────────────────────────────────────────
FORM_WINDOW = 5          # matches for rolling form
FORM_WINDOW_LONG = 10

# ── Model ──────────────────────────────────────────────────────────────────────
TRAIN_CUTOFF_YEAR = 2022  # train on seasons up to and including 2022
RANDOM_SEED = 42
TARGET_CLASSES = ["home_win", "draw", "away_win"]

# ── Time Decay ─────────────────────────────────────────────────────────────────
TIME_DECAY_HALF_LIFE_DAYS = 730    # w=0.5 at 2 years before reference date
ELO_SEASON_REGRESSION = 0.20       # regress 20% toward ELO_INITIAL at season start

# ── EWMA Form ──────────────────────────────────────────────────────────────────
EWMA_ALPHA_SHORT = 0.35            # ~5-match effective memory
EWMA_ALPHA_LONG  = 0.18            # ~10-match effective memory

# ── API ────────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
