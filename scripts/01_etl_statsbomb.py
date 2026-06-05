"""
ETL Pipeline — StatsBomb Open Data → DuckDB + Parquet

Run once (takes 30-90 min depending on hardware due to 12.8 GB of event JSONs).

Usage:
    .venv/Scripts/python scripts/01_etl_statsbomb.py [--skip-events]
"""

import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from tqdm import tqdm

from config import DB_PATH, FEATURES_DIR, STATSBOMB_DIR
from src.data.db.duckdb import get_connection, init_schema
from src.data.statsbomb.loader import (
    load_competitions,
    load_matches,
    load_lineups,
    stream_events_to_parquet,
)


def etl_competitions(con) -> None:
    print("\n[1/4] Loading competitions...")
    df = load_competitions()
    # Keep only the columns we defined in the schema
    cols = ["competition_id", "season_id", "country_name", "competition_name",
            "competition_gender", "season_name"]
    df = df.select([c for c in cols if c in df.columns])
    con.execute("DELETE FROM competitions")
    con.register("_comp_df", df.to_arrow())
    con.execute("INSERT INTO competitions SELECT * FROM _comp_df")
    print(f"   {len(df):,} competition-seasons loaded.")


def etl_matches(con) -> pl.DataFrame:
    print("\n[2/4] Loading matches...")
    t0 = time.time()
    df = load_matches()
    df = df.with_columns(pl.col("match_date").cast(pl.Date))
    con.execute("DELETE FROM matches")
    con.register("_match_df", df.to_arrow())
    con.execute("INSERT INTO matches SELECT * FROM _match_df")
    # Also save as Parquet for fast feature queries
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FEATURES_DIR / "matches_flat.parquet"
    df.write_parquet(out, compression="zstd")
    print(f"   {len(df):,} matches loaded in {time.time()-t0:.1f}s  ->  {out}")
    return df


def etl_lineups(con) -> None:
    print("\n[3/4] Loading lineups...")
    t0 = time.time()
    df = load_lineups()
    if len(df):
        con.execute("DELETE FROM lineups")
        con.register("_lineup_df", df.to_arrow())
        con.execute("INSERT INTO lineups SELECT * FROM _lineup_df")
    print(f"   {len(df):,} player-match rows loaded in {time.time()-t0:.1f}s")


def etl_events(skip: bool = False) -> None:
    if skip:
        print("\n[4/4] Skipping events (--skip-events flag set).")
        return
    print("\n[4/4] Loading events -> Parquet (this is the slow step)...")
    t0 = time.time()
    stream_events_to_parquet(FEATURES_DIR)
    elapsed = time.time() - t0
    print(f"   Events done in {elapsed/60:.1f} min")


def verify(con) -> None:
    print("\n--- Verification ---")
    for table in ("competitions", "matches", "lineups"):
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"   {table:<15}: {n:>10,} rows")

    parquets = list(FEATURES_DIR.glob("events_comp_*.parquet"))
    total_events = 0
    for p in parquets:
        n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{p}')").fetchone()[0]
        total_events += n
    print(f"   events (parquet): {total_events:>10,} rows  ({len(parquets)} files)")
    print("------------------------------------\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-events", action="store_true",
                        help="Skip the slow 12.8 GB event ETL")
    args = parser.parse_args()

    print("=== StatsBomb ETL ===")
    print(f"Source : {STATSBOMB_DIR}")
    print(f"DB     : {DB_PATH}")
    print(f"Output : {FEATURES_DIR}")

    con = get_connection()
    init_schema(con)

    etl_competitions(con)
    etl_matches(con)
    etl_lineups(con)
    etl_events(skip=args.skip_events)
    verify(con)

    con.close()
    print("ETL complete.")


if __name__ == "__main__":
    main()
