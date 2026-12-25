"""
Lazy loaders for StatsBomb open-data JSON files using Polars.
All heavy JSON parsing happens here — keep RAM usage bounded.
"""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl
import duckdb
from tqdm import tqdm

from config import STATSBOMB_DIR, FEATURES_DIR, ETL_WORKERS


# ---------------------------------------------------------------------------
# Explicit schemas — never let Polars infer types from list-of-dicts.
# Polars uses infer_schema_length=100 by default: if a column is all-None in
# the first 100 rows (e.g. shot_statsbomb_xg for non-shot events), it infers
# the column as Null type and crashes when a real float value appears later.
# ---------------------------------------------------------------------------

EVENTS_SCHEMA: dict[str, type] = {
    "match_id":             pl.Int32,
    "index":                pl.Int32,
    "period":               pl.Int8,
    "minute":               pl.Int16,
    "second":               pl.Int16,
    "type":                 pl.String,
    "team_id":              pl.Int32,
    "team_name":            pl.String,
    "player_id":            pl.Int32,
    # Float32 halves memory vs Float64; xG only needs 4-decimal precision
    "location_x":           pl.Float32,
    "location_y":           pl.Float32,
    "shot_statsbomb_xg":    pl.Float32,
    "shot_outcome":         pl.String,
    "pass_length":          pl.Float32,
    "carry_end_location_x": pl.Float32,
}

MATCHES_SCHEMA: dict[str, type] = {
    "match_id":          pl.Int32,
    "match_date":        pl.String,   # cast to Date after DataFrame creation
    "kick_off":          pl.String,
    "competition_id":    pl.Int32,
    "competition_name":  pl.String,
    "season_id":         pl.Int32,
    "season_name":       pl.String,
    "home_team_id":      pl.Int32,
    "home_team_name":    pl.String,
    "away_team_id":      pl.Int32,
    "away_team_name":    pl.String,
    "home_score":        pl.Int16,
    "away_score":        pl.Int16,
    "match_week":        pl.Int16,
    "stadium_name":      pl.String,
    "competition_stage": pl.String,
}

LINEUPS_SCHEMA: dict[str, type] = {
    "match_id":     pl.Int32,
    "team_id":      pl.Int32,
    "team_name":    pl.String,
    "player_id":    pl.Int32,
    "player_name":  pl.String,
    "jersey_number": pl.Int16,
    "country":      pl.String,
    "cards":        pl.Int8,
    "positions":    pl.String,
}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_competitions() -> pl.DataFrame:
    path = STATSBOMB_DIR / "competitions.json"
    return pl.read_json(path)


def _match_files(statsbomb_dir: Path | None = None) -> list[Path]:
    return sorted(((statsbomb_dir or STATSBOMB_DIR) / "matches").rglob("*.json"))


def load_matches(statsbomb_dir: Path | None = None) -> pl.DataFrame:
    frames: list[dict] = []
    for path in _match_files(statsbomb_dir):
        raw = json.loads(path.read_bytes())
        for m in raw:
            frames.append({
                "match_id":          m["match_id"],
                "match_date":        m["match_date"],
                "kick_off":          m.get("kick_off"),
                "competition_id":    m["competition"]["competition_id"],
                "competition_name":  m["competition"]["competition_name"],
                "season_id":         m["season"]["season_id"],
                "season_name":       m["season"]["season_name"],
                "home_team_id":      m["home_team"]["home_team_id"],
                "home_team_name":    m["home_team"]["home_team_name"],
                "away_team_id":      m["away_team"]["away_team_id"],
                "away_team_name":    m["away_team"]["away_team_name"],
                "home_score":        m.get("home_score"),
                "away_score":        m.get("away_score"),
                "match_week":        m.get("match_week"),
                "stadium_name":      (m.get("stadium") or {}).get("name"),
                "competition_stage": (m.get("competition_stage") or {}).get("name"),
            })
    return pl.DataFrame(frames, schema=MATCHES_SCHEMA).with_columns(
        pl.col("match_date").str.to_date().alias("match_date")
    )


def load_lineups() -> pl.DataFrame:
    lineup_dir = STATSBOMB_DIR / "lineups"
    files = sorted(lineup_dir.glob("*.json"))
    frames: list[dict] = []

    for path in tqdm(files, desc="Lineups", unit="file"):
        match_id = int(path.stem)
        raw = json.loads(path.read_bytes())
        for team in raw:
            team_id   = team["team_id"]
            team_name = team["team_name"]
            for player in team.get("lineup", []):
                frames.append({
                    "match_id":     match_id,
                    "team_id":      team_id,
                    "team_name":    team_name,
                    "player_id":    player["player_id"],
                    "player_name":  player["player_name"],
                    "jersey_number": player.get("jersey_number"),
                    "country":      (player.get("country") or {}).get("name"),
                    "cards":        len(player.get("cards", [])),
                    "positions":    ",".join(
                        p.get("position", "") for p in player.get("positions", [])
                    ),
                })

    return pl.DataFrame(frames, schema=LINEUPS_SCHEMA) if frames else pl.DataFrame(schema=LINEUPS_SCHEMA)


# ---------------------------------------------------------------------------
# Event ETL
# ---------------------------------------------------------------------------

def _parse_single_event_file(path: Path) -> list[dict]:
    """
    Extract the columns needed for feature engineering from one match file.
    Returns raw Python dicts — schema enforcement happens in the caller when
    building the Polars DataFrame.
    """
    match_id = int(path.stem)
    raw      = json.loads(path.read_bytes())
    rows: list[dict] = []

    for ev in raw:
        shot     = ev.get("shot") or {}
        location = ev.get("location") or []
        carry    = ev.get("carry") or {}
        carry_end = carry.get("end_location") or []

        rows.append({
            "match_id":             match_id,
            "index":                ev.get("index"),
            "period":               ev.get("period"),
            "minute":               ev.get("minute"),
            "second":               ev.get("second"),
            "type":                 (ev.get("type") or {}).get("name", ""),
            "team_id":              (ev.get("team") or {}).get("id"),
            "team_name":            (ev.get("team") or {}).get("name", ""),
            "player_id":            (ev.get("player") or {}).get("id"),
            "location_x":           float(location[0]) if len(location) > 0 else None,
            "location_y":           float(location[1]) if len(location) > 1 else None,
            "shot_statsbomb_xg":    float(shot["statsbomb_xg"]) if "statsbomb_xg" in shot else None,
            "shot_outcome":         (shot.get("outcome") or {}).get("name"),
            "pass_length":          float(ev["pass"]["length"]) if ev.get("pass") and "length" in ev["pass"] else None,
            "carry_end_location_x": float(carry_end[0]) if len(carry_end) > 0 else None,
        })

    return rows


def _build_match_comp_map() -> dict[int, int]:
    """Single DuckDB query to get match_id -> competition_id mapping."""
    matches_parquet = FEATURES_DIR / "matches_flat.parquet"
    if not matches_parquet.exists():
        return {}
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT match_id, competition_id FROM read_parquet('{matches_parquet}')"
    ).fetchall()
    con.close()
    return {r[0]: r[1] for r in rows}


def stream_events_to_parquet(output_dir: Path) -> None:
    """
    Parse all event JSON files in parallel (ThreadPoolExecutor) and write
    one compressed Parquet file per competition.

    Schema is enforced explicitly via EVENTS_SCHEMA to prevent type-inference
    failures when nullable float columns (xG, pass_length, coordinates) appear
    as all-None in the first rows of a match file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    event_dir = STATSBOMB_DIR / "events"
    all_files = sorted(event_dir.glob("*.json"))

    if not all_files:
        print("No event files found.")
        return

    # One query instead of 4,235 individual DuckDB lookups inside the loop
    match_to_comp = _build_match_comp_map()
    if not match_to_comp:
        print("  Warning: matches_flat.parquet not found — all events go to comp 0")

    # Collect parsed rows grouped by competition
    comp_rows: dict[int, list[dict]] = {}

    with ThreadPoolExecutor(max_workers=ETL_WORKERS) as pool:
        futures = {pool.submit(_parse_single_event_file, f): f for f in all_files}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Events", unit="match"):
            rows = future.result()
            if not rows:
                continue
            mid  = rows[0]["match_id"]
            comp = match_to_comp.get(mid, 0)
            comp_rows.setdefault(comp, []).extend(rows)

    # Write one Parquet per competition with EXPLICIT schema
    print(f"\nWriting {len(comp_rows)} Parquet file(s)...")
    for comp, rows in comp_rows.items():
        # schema=EVENTS_SCHEMA guarantees correct types regardless of row order
        df = pl.DataFrame(rows, schema=EVENTS_SCHEMA)
        fname = output_dir / f"events_comp_{comp}.parquet"
        df.write_parquet(fname, compression="zstd")
        print(f"  events_comp_{comp}.parquet : {len(df):>10,} rows  "
              f"({fname.stat().st_size / 1e6:.1f} MB)")
