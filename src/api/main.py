"""
FastAPI prediction service. Serves the model adopted by the sealed evaluation
(ELO-logit, docs/evaluacion-resultados.md); see src/prediction/predictor.py.

Endpoints:
  GET /health         - liveness + whether the model and match data are loaded
  GET /model          - what is served, how it was evaluated, its limits
  GET /teams          - StatsBomb teams in the loaded data
  GET /predict/teams  - 1X2 probabilities by StatsBomb team IDs (optional as_of date)

Configuration (environment):
  STATSBOMB_DATA_DIR    StatsBomb open-data `data/` dir (default: open-data/data)
  ELO_LOGIT_MODEL_PATH  model parameters (default: models/elo_logit_sealed.json)

Run:
  python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.prediction.predictor import Predictor, UnknownTeamError

MODEL_LIMITS = [
    "Evaluated once on 2023-01-01 → 2025-07-27 (n=1,060), fitted on matches ≤ 2022-12-31 "
    "(docs/evaluacion-resultados.md): Brier 0.1879, log-loss 0.9539, accuracy 56.0%.",
    "The test set is 73% women's club-league matches (771/1,060); StatsBomb coverage is heavily "
    "selected, so results do not transfer to arbitrary leagues.",
    "No market (bookmaker) baseline was evaluated.",
    "Home advantage is applied even at neutral venues; the model over-predicts home wins in the "
    "middle deciles of P(home win).",
    "Labels are the final StatsBomb score (extra time included in knockout games).",
    "Teams without any earlier match in the loaded data get no prediction (HTTP 422).",
    "Ratings use only matches in the loaded StatsBomb data; `ratings_through` is the last one used.",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests may inject a predictor before startup.
    if getattr(app.state, "predictor", None) is None:
        try:
            app.state.predictor = Predictor.from_config()
            app.state.load_error = None
        except Exception as e:  # report on /health instead of crashing
            app.state.predictor = None
            app.state.load_error = f"{type(e).__name__}: {e}"
    yield


app = FastAPI(
    title="Football Predictor API",
    description="1X2 probabilities from the ELO-logit model adopted by the sealed evaluation",
    version="3.0.0",
    lifespan=lifespan,
)
app.state.predictor = None
app.state.load_error = None

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _predictor(request: Request) -> Predictor:
    p = request.app.state.predictor
    if p is None:
        raise HTTPException(503, f"Model not loaded: {request.app.state.load_error}")
    return p


class TeamRef(BaseModel):
    id: int
    name: str
    elo_pre: float
    matches_before: int


class PredictionResponse(BaseModel):
    home_team: TeamRef
    away_team: TeamRef
    as_of: date
    ratings_through: date
    elo_diff_pre: float
    probabilities: dict[str, float]
    model: dict


class TeamItem(BaseModel):
    id: int
    name: str | None
    matches: int
    last_match_date: date


class TeamsResponse(BaseModel):
    teams: list[TeamItem]
    count: int


@app.get("/health")
def health(request: Request):
    p = request.app.state.predictor
    return {
        "status": "ok",
        "model_loaded": p is not None,
        "model": "elo_logit" if p is not None else None,
        "data_last_match_date": p.data_last_match_date.isoformat() if p is not None else None,
        "load_error": request.app.state.load_error,
    }


@app.get("/model")
def model_card(request: Request):
    p = _predictor(request)
    return {
        "served_model": "elo_logit",
        "description": "Multinomial logistic regression on the pre-match ELO difference (home − away)",
        "parameters": p.model.to_dict(),
        "data": {"matches": p.matches.height, "last_match_date": p.data_last_match_date.isoformat()},
        "inputs_used": "final scores of matches strictly before `as_of` (no xG, shots or same-match data)",
        "limits": MODEL_LIMITS,
    }


@app.get("/teams", response_model=TeamsResponse)
def list_teams(request: Request):
    teams = _predictor(request).teams()
    return {"teams": teams, "count": len(teams)}


@app.get("/predict/teams", response_model=PredictionResponse)
def predict_by_teams(
    request: Request,
    home_id: Annotated[int, Query(description="StatsBomb home team ID")],
    away_id: Annotated[int, Query(description="StatsBomb away team ID")],
    as_of: Annotated[date | None, Query(
        description="Kick-off date; only matches strictly before it are used (default: today)")] = None,
):
    p = _predictor(request)
    try:
        pred = p.predict(home_team_id=home_id, away_team_id=away_id, as_of=as_of)
    except UnknownTeamError as e:
        raise HTTPException(422, {
            "error": "no_elo_history",
            "team_ids": e.team_ids,
            "as_of": e.as_of.isoformat(),
            "message": str(e),
        })
    except ValueError as e:
        raise HTTPException(422, {"error": "invalid_request", "message": str(e)})
    return pred.to_dict()
