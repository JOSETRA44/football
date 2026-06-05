"""
Typed wrappers for the Sportmonks API v3 endpoints used in the prediction pipeline.
"""

from typing import Any

from src.data.sportmonks.client import SportmonksClient


class FootballEndpoints:
    def __init__(self, client: SportmonksClient):
        self.c = client

    # ── Static reference data ──────────────────────────────────────────────────

    def get_leagues(self) -> list[dict]:
        return self.c.paginate("leagues", {"filters": "populate"})

    def get_seasons(self, league_id: int | None = None) -> list[dict]:
        path = f"seasons" if not league_id else f"seasons/leagues/{league_id}"
        return self.c.paginate(path, {"filters": "populate"})

    def get_teams(self, season_id: int) -> list[dict]:
        return self.c.paginate(f"teams/seasons/{season_id}", {"filters": "populate"})

    def get_team(self, team_id: int) -> dict:
        return self.c.get(f"teams/{team_id}", {"include": "country"}).get("data", {})

    # ── Fixtures ───────────────────────────────────────────────────────────────

    def get_fixtures_by_date(self, date: str, league_ids: list[int] | None = None) -> list[dict]:
        """date: YYYY-MM-DD"""
        params: dict[str, Any] = {
            "include": "participants;scores;league;season",
        }
        if league_ids:
            params["filters"] = f"fixtureLeagues:{','.join(str(i) for i in league_ids)}"
        return self.c.paginate(f"fixtures/date/{date}", params)

    def get_fixture(self, fixture_id: int) -> dict:
        return self.c.get(
            f"fixtures/{fixture_id}",
            {"include": "participants;scores;odds;statistics;lineups"}
        ).get("data", {})

    def get_upcoming_fixtures(self, league_ids: list[int] | None = None, days_ahead: int = 7) -> list[dict]:
        """Fixtures scheduled in the next N days."""
        from datetime import date, timedelta
        today = date.today()
        params: dict[str, Any] = {
            "include": "participants;odds;league",
            "filters": f"fixtureLeagues:{','.join(str(i) for i in league_ids)}" if league_ids else "populate",
        }
        all_fixtures = []
        for d in range(days_ahead):
            day = (today + timedelta(days=d)).isoformat()
            all_fixtures.extend(self.c.paginate(f"fixtures/date/{day}", params))
        return all_fixtures

    # ── Live data ──────────────────────────────────────────────────────────────

    def get_livescores(self, league_ids: list[int] | None = None) -> list[dict]:
        """Live scores for all in-play matches (poll every 10s)."""
        params: dict[str, Any] = {
            "include": "scores;events;participants",
        }
        if league_ids:
            params["filters"] = f"fixtureLeagues:{','.join(str(i) for i in league_ids)}"
        data = self.c.get("livescores/latest", params)
        return data.get("data", [])

    def get_live_trends(self, league_ids: list[int] | None = None) -> list[dict]:
        """Trends updated once per minute — poll separately from livescores."""
        params: dict[str, Any] = {"include": "trends"}
        if league_ids:
            params["filters"] = f"fixtureLeagues:{','.join(str(i) for i in league_ids)}"
        data = self.c.get("livescores/inplay", params)
        return data.get("data", [])

    # ── Odds ───────────────────────────────────────────────────────────────────

    def get_odds_for_fixture(self, fixture_id: int) -> list[dict]:
        data = self.c.get(f"odds/fixtures/{fixture_id}", {"include": "bookmaker"})
        return data.get("data", [])
