"""
Sportmonks sync: fetch upcoming fixtures and print predictions.

Usage:
    .venv/Scripts/python scripts/04_sync_sportmonks.py --days 7 --leagues 8,564
    (league IDs: 8=Premier League, 564=La Liga in Sportmonks)
"""

import sys, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.sportmonks.client import SportmonksClient
from src.data.sportmonks.endpoints import FootballEndpoints
from src.data.sportmonks.sync import extract_implied_probs_from_odds
from src.prediction.predictor import Predictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=3, help="Days ahead to fetch")
    parser.add_argument("--leagues", type=str, default="", help="Comma-separated Sportmonks league IDs")
    args = parser.parse_args()

    league_ids = [int(x) for x in args.leagues.split(",") if x] or None

    print("Loading predictor...")
    predictor = Predictor.get()

    print(f"Fetching upcoming fixtures ({args.days} days ahead)...")
    with SportmonksClient() as client:
        ep = FootballEndpoints(client)
        fixtures = ep.get_upcoming_fixtures(league_ids=league_ids, days_ahead=args.days)

    print(f"Found {len(fixtures)} fixtures\n")

    for fx in fixtures:
        participants = fx.get("participants", [])
        home = next((p for p in participants if (p.get("meta") or {}).get("location") == "home"), None)
        away = next((p for p in participants if (p.get("meta") or {}).get("location") == "away"), None)
        if not home or not away:
            continue

        odds_data = fx.get("odds", [])
        implied_probs = extract_implied_probs_from_odds(odds_data) if odds_data else None

        pred = predictor.predict(
            home_team_id=home.get("id", 0),
            away_team_id=away.get("id", 0),
            home_team_name=home.get("name", "Home"),
            away_team_name=away.get("name", "Away"),
            fixture_id=fx.get("id"),
            implied_probs=implied_probs,
        )

        print(f"{fx.get('starting_at', 'N/A')} | {pred.home_team} vs {pred.away_team}")
        print(f"  Home={pred.p_home_win:.1%}  Draw={pred.p_draw:.1%}  Away={pred.p_away_win:.1%}")
        if pred.ev_home is not None:
            ev_max = max(pred.ev_home, pred.ev_draw or -99, pred.ev_away or -99)
            if ev_max > 0:
                print(f"  ** EDGE DETECTED  EV_home={pred.ev_home:+.2%} EV_draw={pred.ev_draw:+.2%} EV_away={pred.ev_away:+.2%}")
        print()


if __name__ == "__main__":
    main()
