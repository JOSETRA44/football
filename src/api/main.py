"""
FastAPI prediction service.

Endpoints:
  GET /health              - liveness check
  GET /teams               - list all teams in the database
  GET /predict/teams       - predict by team IDs
  GET /predict/{fixture_id} - predict by Sportmonks fixture ID (fetches odds too)
  GET /upcoming            - list upcoming fixtures with predictions

Run:
  .venv/Scripts/python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.prediction.predictor import Predictor, Prediction


_predictor: Predictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor
    print("Loading models...")
    _predictor = Predictor.get()
    print("Models loaded. API ready.")
    yield
    _predictor = None


app = FastAPI(
    title="Football Predictor API",
    description="Match outcome predictions using xG, ELO, and ML ensemble",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictionResponse(BaseModel):
    fixture_id: int | None
    home_team: str
    away_team: str
    probabilities: dict
    expected_value: dict
    implied_market_probs: dict | None
    score_prediction: dict | None = None


class TeamItem(BaseModel):
    id: int
    name: str


class TeamsResponse(BaseModel):
    teams: list[TeamItem]
    count: int


class UpcomingResponse(BaseModel):
    count: int
    fixtures: list[dict]
    warning: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _predictor is not None}


@app.get("/teams", response_model=TeamsResponse)
def list_teams():
    """Return all teams available in the StatsBomb database."""
    try:
        import duckdb
        import os

        db_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "db", "football.duckdb")
        db_path = os.path.normpath(db_path)

        con = duckdb.connect(db_path, read_only=True)
        rows = con.execute("""
            SELECT team_id, team_name
            FROM (
                SELECT home_team_id AS team_id, home_team_name AS team_name FROM matches
                UNION
                SELECT away_team_id, away_team_name FROM matches
            ) t
            ORDER BY team_name
        """).fetchall()
        con.close()

        teams = [{"id": r[0], "name": r[1]} for r in rows if r[1]]
        return {"teams": teams, "count": len(teams)}
    except Exception as e:
        raise HTTPException(500, f"Database error: {e}")


@app.get("/predict/teams", response_model=PredictionResponse)
def predict_by_teams(
    home_id: Annotated[int, Query(description="StatsBomb home team ID")],
    away_id: Annotated[int, Query(description="StatsBomb away team ID")],
    home_name: str = "Home",
    away_name: str = "Away",
):
    if _predictor is None:
        raise HTTPException(503, "Model not loaded")
    pred = _predictor.predict(
        home_team_id=home_id,
        away_team_id=away_id,
        home_team_name=home_name,
        away_team_name=away_name,
    )
    return pred.to_dict()


@app.get("/predict/{fixture_id}", response_model=PredictionResponse)
def predict_fixture(fixture_id: int):
    """
    Predict using a Sportmonks fixture ID.
    Fetches the fixture (teams) and odds from Sportmonks, then runs prediction.
    """
    if _predictor is None:
        raise HTTPException(503, "Model not loaded")

    try:
        from src.data.sportmonks.client import SportmonksClient
        from src.data.sportmonks.endpoints import FootballEndpoints
        from src.data.sportmonks.sync import extract_implied_probs_from_odds

        with SportmonksClient() as client:
            ep = FootballEndpoints(client)
            fixture = ep.get_fixture(fixture_id)
            odds_data = ep.get_odds_for_fixture(fixture_id)
    except Exception as e:
        raise HTTPException(502, f"Sportmonks API error: {e}")

    participants = fixture.get("participants", [])
    home = next((p for p in participants if (p.get("meta") or {}).get("location") == "home"), None)
    away = next((p for p in participants if (p.get("meta") or {}).get("location") == "away"), None)

    if not home or not away:
        raise HTTPException(422, "Could not identify home/away teams in fixture")

    implied_probs = extract_implied_probs_from_odds(odds_data)

    pred = _predictor.predict(
        home_team_id=home.get("id", 0),
        away_team_id=away.get("id", 0),
        home_team_name=home.get("name", "Home"),
        away_team_name=away.get("name", "Away"),
        fixture_id=fixture_id,
        implied_probs=implied_probs,
    )
    return pred.to_dict()


@app.get("/upcoming", response_model=UpcomingResponse)
def upcoming_fixtures(
    league_ids: Annotated[str | None, Query(description="Comma-separated Sportmonks league IDs")] = None,
    days: int = 7,
):
    """Return upcoming fixtures with predictions. Returns empty list gracefully if off-season."""
    if _predictor is None:
        raise HTTPException(503, "Model not loaded")

    warning: str | None = None

    try:
        from src.data.sportmonks.client import SportmonksClient
        from src.data.sportmonks.endpoints import FootballEndpoints

        ids = [int(x) for x in league_ids.split(",")] if league_ids else None

        with SportmonksClient() as client:
            ep = FootballEndpoints(client)
            fixtures = ep.get_upcoming_fixtures(league_ids=ids, days_ahead=days)
    except Exception as e:
        # Off-season, no fixtures, or API error — return empty list with warning
        warning = str(e)
        fixtures = []

    if not fixtures:
        return {"count": 0, "fixtures": [], "warning": warning}

    predictions = []
    for fx in fixtures:
        try:
            participants = fx.get("participants", [])
            home = next((p for p in participants if (p.get("meta") or {}).get("location") == "home"), None)
            away = next((p for p in participants if (p.get("meta") or {}).get("location") == "away"), None)
            if not home or not away:
                continue

            odds_data = fx.get("odds", [])

            try:
                from src.data.sportmonks.sync import extract_implied_probs_from_odds
                implied_probs = extract_implied_probs_from_odds(odds_data) if odds_data else None
            except Exception:
                implied_probs = None

            pred = _predictor.predict(
                home_team_id=home.get("id", 0),
                away_team_id=away.get("id", 0),
                home_team_name=home.get("name", "Home"),
                away_team_name=away.get("name", "Away"),
                fixture_id=fx.get("id"),
                implied_probs=implied_probs,
            )
            predictions.append({
                "date": fx.get("starting_at"),
                **pred.to_dict(),
            })
        except Exception:
            continue

    return {"count": len(predictions), "fixtures": predictions}
