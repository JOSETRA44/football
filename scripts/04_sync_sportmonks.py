"""
Sportmonks: list upcoming fixtures (requires SPORTMONKS_API_TOKEN).

It does NOT predict them. The served model (ELO-logit) rates StatsBomb team
IDs; Sportmonks uses a different ID space and there is no mapping between the
two in this repository, so feeding Sportmonks IDs to the predictor would rate
the wrong team or no team at all. Predict with StatsBomb IDs through the API
(GET /predict/teams) instead.

Usage:
    python scripts/04_sync_sportmonks.py --days 7 --leagues 8,564
    (league IDs: 8=Premier League, 564=La Liga in Sportmonks)
"""

import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.sportmonks.client import SportmonksClient
from src.data.sportmonks.endpoints import FootballEndpoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=3, help="Days ahead to fetch")
    parser.add_argument("--leagues", type=str, default="", help="Comma-separated Sportmonks league IDs")
    args = parser.parse_args()

    league_ids = [int(x) for x in args.leagues.split(",") if x] or None

    print(f"Fetching upcoming fixtures ({args.days} days ahead)...")
    with SportmonksClient() as client:
        ep = FootballEndpoints(client)
        fixtures = ep.get_upcoming_fixtures(league_ids=league_ids, days_ahead=args.days)

    print(f"Found {len(fixtures)} fixtures (not predicted: Sportmonks IDs are not StatsBomb IDs)\n")
    for fx in fixtures:
        participants = fx.get("participants", [])
        home = next((p for p in participants if (p.get("meta") or {}).get("location") == "home"), None)
        away = next((p for p in participants if (p.get("meta") or {}).get("location") == "away"), None)
        if home and away:
            print(f"{fx.get('starting_at', 'N/A')} | {home.get('name')} vs {away.get('name')}")


if __name__ == "__main__":
    main()
