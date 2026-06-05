"""DuckDB connection factory and helper queries."""

import duckdb
from pathlib import Path
from config import DB_PATH


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def init_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS competitions (
            competition_id   INTEGER,
            season_id        INTEGER,
            country_name     VARCHAR,
            competition_name VARCHAR,
            competition_gender VARCHAR,
            season_name      VARCHAR,
            PRIMARY KEY (competition_id, season_id)
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS matches (
            match_id          INTEGER PRIMARY KEY,
            match_date        DATE,
            kick_off          VARCHAR,
            competition_id    INTEGER,
            competition_name  VARCHAR,
            season_id         INTEGER,
            season_name       VARCHAR,
            home_team_id      INTEGER,
            home_team_name    VARCHAR,
            away_team_id      INTEGER,
            away_team_name    VARCHAR,
            home_score        INTEGER,
            away_score        INTEGER,
            match_week        INTEGER,
            stadium_name      VARCHAR,
            competition_stage VARCHAR
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS lineups (
            match_id     INTEGER,
            team_id      INTEGER,
            team_name    VARCHAR,
            player_id    INTEGER,
            player_name  VARCHAR,
            jersey_number INTEGER,
            country      VARCHAR,
            cards        INTEGER,
            positions    VARCHAR
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS sportmonks_teams (
            sm_team_id   INTEGER PRIMARY KEY,
            sm_team_name VARCHAR,
            sb_team_id   INTEGER,
            sb_team_name VARCHAR
        )
    """)
