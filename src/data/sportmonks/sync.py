"""
Bulk + incremental sync strategy for Sportmonks data.
Follows the pattern documented in info.md:
  1. Bulk: filters=populate, page_size=1000
  2. Incremental: filters=idAfter:{lastId}
"""

import time
from datetime import date, timedelta
from pathlib import Path

from src.data.sportmonks.client import SportmonksClient
from src.data.sportmonks.endpoints import FootballEndpoints
from src.data.db.duckdb import get_connection


def sync_static_entities(client: SportmonksClient) -> None:
    """Cache leagues, seasons, teams — rarely change, long TTL."""
    ep = FootballEndpoints(client)
    con = get_connection()

    # Leagues
    leagues = ep.get_leagues()
    if leagues:
        con.execute("CREATE TABLE IF NOT EXISTS sm_leagues (id INTEGER PRIMARY KEY, name VARCHAR, country_id INTEGER)")
        for lg in leagues:
            con.execute(
                "INSERT OR REPLACE INTO sm_leagues VALUES (?, ?, ?)",
                [lg.get("id"), lg.get("name"), (lg.get("country") or {}).get("id")]
            )
        print(f"  Synced {len(leagues)} leagues")

    con.close()


def get_fixtures_for_prediction(
    client: SportmonksClient,
    league_ids: list[int],
    days_ahead: int = 7
) -> list[dict]:
    """Fetch upcoming fixtures with odds for prediction."""
    ep = FootballEndpoints(client)
    fixtures = ep.get_upcoming_fixtures(league_ids=league_ids, days_ahead=days_ahead)
    print(f"  Fetched {len(fixtures)} upcoming fixtures")
    return fixtures


def extract_implied_probs_from_odds(odds_data: list[dict]) -> dict[str, float] | None:
    """
    Parse Sportmonks odds into implied probabilities for 1X2 market.
    Returns {home, draw, away} or None if odds unavailable.
    """
    market_1x2 = [o for o in odds_data if o.get("market_description") == "3Way Result"]
    if not market_1x2:
        return None

    probs = {}
    for odd in market_1x2:
        label = odd.get("label", "").lower()
        value = odd.get("value")
        if value and float(value) > 0:
            implied = 1.0 / float(value)
            if label in ("1", "home"):
                probs["home"] = implied
            elif label in ("x", "draw"):
                probs["draw"] = implied
            elif label in ("2", "away"):
                probs["away"] = implied

    if len(probs) == 3:
        total = sum(probs.values())
        return {k: v / total for k, v in probs.items()}  # normalize overround

    return None
