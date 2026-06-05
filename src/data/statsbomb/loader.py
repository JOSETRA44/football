"""
Lazy loaders for StatsBomb open-data JSON files using Polars.
All heavy JSON parsing happens here — keep RAM usage bounded.
"""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterator

import polars as pl
import duckdb
from tqdm import tqdm

from config import STATSBOMB_DIR, ETL_WORKERS


def load_competitions() -> pl.DataFrame:
    path = STATSBOMB_DIR / "competitions.json"
    return pl.read_json(path)


def _match_files() -> list[Path]:
    return sorted((STATSBOMB_DIR / "matches").rglob("*.json"))


def load_matches() -> pl.DataFrame:
    frames = []
    for path in _match_files():
        raw = json.loads(path.read_bytes())
        for m in raw:
            # Flatten nested dicts we need; discard the rest
            frames.append({
                "match_id": m["match_id"],
                "match_date": m["match_date"],
                "kick_off": m.get("kick_off"),
                "competition_id": m["competition"]["competition_id"],
                "competition_name": m["competition"]["competition_name"],
                "season_id": m["season"]["season_id"],
                "season_name": m["season"]["season_name"],
                "home_team_id": m["home_team"]["home_team_id"],
                "home_team_name": m["home_team"]["home_team_name"],
                "away_team_id": m["away_team"]["away_team_id"],
                "away_team_name": m["away_team"]["away_team_name"],
                "home_score": m.get("home_score"),
                "away_score": m.get("away_score"),
                "match_week": m.get("match_week"),
                "stadium_name": (m.get("stadium") or {}).get("name"),
                "competition_stage": (m.get("competition_stage") or {}).get("name"),
            })
    return pl.DataFrame(frames)


def load_lineups() -> pl.DataFrame:
    """Return one row per player per match (flattened)."""
    lineup_dir = STATSBOMB_DIR / "lineups"
    files = sorted(lineup_dir.glob("*.json"))
    frames = []

    for path in tqdm(files, desc="Lineups", unit="file"):
        match_id = int(path.stem)
        raw = json.loads(path.read_bytes())
        for team in raw:
            team_id = team["team_id"]
            team_name = team["team_name"]
            for player in team.get("lineup", []):
                frames.append({
                    "match_id": match_id,
                    "team_id": team_id,
                    "team_name": team_name,
                    "player_id": player["player_id"],
                    "player_name": player["player_name"],
                    "jersey_number": player.get("jersey_number"),
                    "country": (player.get("country") or {}).get("name"),
                    "cards": len(player.get("cards", [])),
                    "positions": ",".join(
                        p.get("position", "") for p in player.get("positions", [])
                    ),
                })

    return pl.DataFrame(frames) if frames else pl.DataFrame()


def _parse_single_event_file(path: Path) -> list[dict]:
    """Extract only the columns needed for feature engineering from one match."""
    match_id = int(path.stem)
    raw = json.loads(path.read_bytes())
    rows = []
    for ev in raw:
        ev_type = ev.get("type", {}).get("name", "")
        shot = ev.get("shot", {}) or {}
        location = ev.get("location") or []
        rows.append({
            "match_id": match_id,
            "index": ev.get("index"),
            "period": ev.get("period"),
            "minute": ev.get("minute"),
            "second": ev.get("second"),
            "type": ev_type,
            "team_id": (ev.get("team") or {}).get("id"),
            "team_name": (ev.get("team") or {}).get("name"),
            "player_id": (ev.get("player") or {}).get("id"),
            "location_x": location[0] if len(location) > 0 else None,
            "location_y": location[1] if len(location) > 1 else None,
            "shot_statsbomb_xg": shot.get("statsbomb_xg"),
            "shot_outcome": (shot.get("outcome") or {}).get("name"),
            "pass_length": (ev.get("pass") or {}).get("length"),
            "carry_end_location_x": ((ev.get("carry") or {}).get("end_location") or [None])[0],
        })
    return rows


def stream_events_to_parquet(output_dir: Path, competition_id: int | None = None) -> None:
    """
    Parse all event JSON files in parallel and write one Parquet per competition.
    Uses ThreadPoolExecutor so JSON I/O doesn't block the GIL excessively.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    event_dir = STATSBOMB_DIR / "events"
    all_files = sorted(event_dir.glob("*.json"))

    if not all_files:
        print("No event files found.")
        return

    # Group files by competition via the matches table in DuckDB (pre-loaded)
    # For initial ETL we process all files and bucket into per-competition Parquets
    con = duckdb.connect()
    try:
        matches_parquet = output_dir.parent / "features" / "matches_flat.parquet"
        if matches_parquet.exists():
            con.execute(f"CREATE TABLE matches AS SELECT * FROM read_parquet('{matches_parquet}')")
            has_matches = True
        else:
            has_matches = False
    except Exception:
        has_matches = False

    # Process files in parallel, collecting results by competition
    comp_rows: dict[int, list[dict]] = {}

    with ThreadPoolExecutor(max_workers=ETL_WORKERS) as pool:
        futures = {pool.submit(_parse_single_event_file, f): f for f in all_files}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Events", unit="match"):
            rows = future.result()
            if not rows:
                continue
            mid = rows[0]["match_id"]
            # If we know the competition, group; else put under key 0
            comp = 0
            if has_matches:
                r = con.execute(
                    f"SELECT competition_id FROM matches WHERE match_id = {mid} LIMIT 1"
                ).fetchone()
                comp = r[0] if r else 0
            comp_rows.setdefault(comp, []).extend(rows)

    con.close()

    print(f"\nWriting {len(comp_rows)} Parquet file(s)...")
    for comp, rows in comp_rows.items():
        df = pl.DataFrame(rows)
        fname = output_dir / f"events_comp_{comp}.parquet"
        df.write_parquet(fname, compression="zstd")
        print(f"  {fname.name}: {len(df):,} rows")
