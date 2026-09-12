# Football Predictor — Documentación Técnica

Motor de predicción de resultados de fútbol (1X2 + marcador exacto) basado en 12.8 GB de datos
históricos de eventos de StatsBomb, datos en vivo de la API Sportmonks v3, y un ensemble calibrado
XGBoost + LightGBM, complementado con un modelo de marcador Dixon-Coles.

> Este documento amplía y actualiza el `README.md` del repositorio, incorporando componentes que
> no estaban descritos ahí (modelo de marcador, corrección Dixon-Coles, decaimiento temporal de
> muestras, momentum de ELO y el endpoint `/teams`).

---

## Tabla de contenidos

1. [Visión general](#visión-general)
2. [Arquitectura](#arquitectura)
3. [Stack tecnológico](#stack-tecnológico)
4. [Estructura del proyecto](#estructura-del-proyecto)
5. [Instalación](#instalación)
6. [Pipeline de datos y entrenamiento](#pipeline-de-datos-y-entrenamiento)
7. [Feature engineering en detalle](#feature-engineering-en-detalle)
8. [Modelos](#modelos)
9. [API REST](#api-rest)
10. [Esquema de base de datos](#esquema-de-base-de-datos)
11. [Cliente Sportmonks](#cliente-sportmonks)
12. [Configuración (`config.py`)](#configuración-configpy)
13. [Métricas de validación](#métricas-de-validación)
14. [Roadmap](#roadmap)

---

## Visión general

El sistema:

1. Ingesta datos tácticos granulares (tiros, pases, conducciones, xG) de más de 4,235 partidos en
   25+ competiciones (1958–2025) provenientes de StatsBomb.
2. Calcula ~53 features predictivas (ELO, forma, xG, head-to-head, descanso, contexto de temporada).
3. Entrena un **ensemble de clasificación** (XGBoost + LightGBM apilados con un meta-learner de
   regresión logística) que produce probabilidades calibradas para el resultado 1X2.
4. Entrena, además, un **modelo de marcador exacto** (dos regresores XGBoost + corrección
   bivariada de Poisson Dixon-Coles) que produce una matriz completa de probabilidades de marcador.
5. Sirve ambos modelos vía una API FastAPI, combinando predicciones históricas con datos en vivo de
   fixtures y cuotas desde Sportmonks para calcular valor esperado (EV) contra el mercado.

**Rendimiento de validación** (1,060 partidos fuera de muestra, 2023–2025):

| Métrica | Valor | Referencia |
|---|---|---|
| Brier Score | **0.1858** | < 0.22 (experto humano) |
| Accuracy | **55.6%** | 33% (aleatorio), ~45% (naive) |
| Log-Loss | **0.9446** | — |

---

## Arquitectura

```
                      ┌──────────────────────────────────────┐
                      │           FastAPI  :8000              │
                      └──────────────────┬───────────────────┘
                                         │
                      ┌──────────────────▼───────────────────┐
                      │        Predictor (src/prediction)     │
                      │  reconstruye ELO/forma en tiempo real │
                      └───────┬──────────────────┬───────────┘
                              │                  │
               ┌──────────────▼──────┐  ┌────────▼─────────────┐
               │ StackingEnsemble    │  │ ScorePredictor        │
               │ XGBoost + LightGBM  │  │ XGBoost (λ, μ)        │
               │ + LogReg meta       │  │ + Dixon-Coles (ρ MLE) │
               │ → P(1X2)            │  │ → matriz de marcador  │
               └──────────────────────┘  └───────────────────────┘
                              │
               ┌──────────────┴──────────────────┐
               │      Feature pipeline            │
               │  ELO · Form · EWMA · H2H · xG    │
               │  (src/features/)                 │
               └──────────────┬───────────────────┘
                              │
               ┌──────────────┴──────────────────┐
               │                                 │
   ┌───────────▼──────────┐        ┌─────────────▼──────────┐
   │  DuckDB (histórico)   │        │  Sportmonks API v3     │
   │  data/db/football.duckdb│      │  src/data/sportmonks/  │
   └─────────────┬──────────┘        └───────────────────────┘
                 │
   ┌─────────────▼───────────┐
   │  StatsBomb Parquets      │
   │  data/features/*.parquet │
   └──────────────────────────┘
```

**Patrón**: monolito modular. Capas claramente separadas (data → features → models → prediction →
api) sin importaciones cruzadas entre capas. Puede descomponerse en microservicios si la escala lo
requiere.

---

## Stack tecnológico

| Capa | Tecnología | Por qué |
|---|---|---|
| Procesamiento de datos | **Polars** | Motor columnar en Rust; 10–100x más rápido que Pandas para 12 GB de JSON |
| Base analítica | **DuckDB** | OLAP embebido, lee Parquet nativamente, sin servidor |
| Formato de almacenamiento | **Parquet / zstd** | Columnar, comprimido, lectura selectiva de columnas |
| ML (clasificación 1X2) | **XGBoost + LightGBM** | Estado del arte en datos tabulares; calibrados con Isotonic Regression |
| Ensemble | **LogisticRegression** (meta-learner) | Apila las probabilidades de los modelos base |
| ML (marcador) | **XGBoost (regresión)** + **Dixon-Coles** | Estima λ/μ (goles esperados) y corrige la sub/sobre-estimación de marcadores bajos |
| API | **FastAPI** | Async, tipado, documentación OpenAPI automática |
| Datos en vivo | **Sportmonks API v3** | Fixtures, cuotas, resultados en vivo |
| Cliente HTTP | **httpx + tenacity** | Rate limiting con token bucket, backoff exponencial |
| Datos históricos | **StatsBomb open-data** | 4,235 partidos, 25+ competiciones, eventos completos |

Dependencias completas en [`requirements.txt`](requirements.txt).

---

## Estructura del proyecto

```
football/
├── src/
│   ├── data/
│   │   ├── statsbomb/
│   │   │   └── loader.py            # JSON → Polars con esquemas explícitos
│   │   ├── sportmonks/
│   │   │   ├── client.py            # Cliente HTTP + rate limiter (token bucket) + retry
│   │   │   ├── endpoints.py         # Fixtures, livescores, odds
│   │   │   └── sync.py              # Sincronización + extracción de probabilidades implícitas
│   │   └── db/
│   │       └── duckdb.py            # Fábrica de conexión + inicialización de esquema
│   ├── features/
│   │   ├── elo.py                   # ELO dinámico con K adaptativo, regresión de temporada y momentum
│   │   ├── xg.py                    # Agregación de xG desde Parquets de eventos
│   │   ├── form.py                  # Forma reciente (ventanas de 5/10 partidos)
│   │   ├── h2h.py                   # Historial cara a cara
│   │   ├── time_decay.py            # Pesos de muestra con decaimiento exponencial
│   │   └── pipeline.py              # Orquesta todas las features → training_set.parquet
│   ├── models/
│   │   ├── train.py                 # División temporal train/val, calibración
│   │   ├── ensemble.py              # Ensemble de apilamiento (stacking)
│   │   ├── dixon_coles.py           # Corrección bivariada de Poisson (marcadores bajos)
│   │   ├── score_model.py           # Regresores λ/μ + estimación MLE de ρ
│   │   └── evaluate.py              # Brier, log-loss, ROI simulado
│   ├── prediction/
│   │   └── predictor.py             # Cómputo de features en tiempo real + inferencia
│   └── api/
│       └── main.py                  # Endpoints FastAPI
├── scripts/
│   ├── 01_etl_statsbomb.py          # ETL histórico (una sola vez)
│   ├── 02_feature_engineering.py
│   ├── 03_train_models.py           # Entrena el ensemble 1X2
│   ├── 04_sync_sportmonks.py        # Fixtures próximos + predicciones
│   ├── 05_backtest.py               # Evaluación fuera de muestra
│   └── 06_train_score_model.py      # Entrena el modelo de marcador Dixon-Coles
├── data/
│   ├── db/football.duckdb           # Base DuckDB (gitignored)
│   ├── features/*.parquet           # Features calculadas (gitignored)
│   └── models/*.joblib              # Artefactos de modelos entrenados (gitignored)
├── open-data/                       # Datos crudos de StatsBomb (gitignored)
├── tests/                           # Suite de pruebas
├── config.py                        # Configuración central: rutas, parámetros de ELO/modelo
└── requirements.txt
```

---

## Instalación

**Requisitos**: Python 3.12+, ~15 GB de espacio libre (eventos de StatsBomb), ~4 GB de RAM.

```bash
# 1. Clonar y entrar al proyecto
git clone <repo-url> && cd football

# 2. Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar credenciales (.env)
#    SPORTMONKS_API_TOKEN=tu_token_aqui
```

---

## Pipeline de datos y entrenamiento

El pipeline está numerado del 01 al 06 y debe ejecutarse en orden.

### Paso 1 — ETL histórico (`scripts/01_etl_statsbomb.py`)

Carga el JSON de StatsBomb en DuckDB y escribe Parquets de eventos.

```bash
# ETL completo, incluyendo 12.8 GB de eventos (lento pero necesario para xG)
.venv\Scripts\python scripts/01_etl_statsbomb.py

# Modo rápido: omite eventos, usa solo datos a nivel de partido (Brier ~0.19)
.venv\Scripts\python scripts/01_etl_statsbomb.py --skip-events
```

**Salida**:
- `data/db/football.duckdb` — tablas `competitions`, `matches`, `lineups`
- `data/features/matches_flat.parquet`
- `data/features/events_comp_*.parquet` — un archivo por competición

### Paso 2 — Feature engineering (`scripts/02_feature_engineering.py`)

```bash
.venv\Scripts\python scripts/02_feature_engineering.py
```

**Salida**: `data/features/training_set.parquet` (~3,961 filas × ~55 columnas, incluyendo
`sample_weight`).

### Paso 3 — Entrenamiento del ensemble 1X2 (`scripts/03_train_models.py`)

División temporal: entrenamiento ≤ `TRAIN_CUTOFF_YEAR` (2022 por defecto), validación 2023–2025.

```bash
.venv\Scripts\python scripts/03_train_models.py
```

**Salida**: `data/models/xgboost.joblib`, `lightgbm.joblib`, `ensemble.joblib`

### Paso 4 — Predicciones en vivo vía Sportmonks (`scripts/04_sync_sportmonks.py`)

```bash
# Fixtures próximos de Premier League (id=8) y La Liga (id=564)
.venv\Scripts\python scripts/04_sync_sportmonks.py --days 7 --leagues 8,564
```

### Paso 5 — Backtesting (`scripts/05_backtest.py`)

```bash
.venv\Scripts\python scripts/05_backtest.py
```

### Paso 6 — Entrenamiento del modelo de marcador (`scripts/06_train_score_model.py`)

Entrena dos regresores XGBoost (goles esperados local `λ` y visitante `μ`) y estima el parámetro
`ρ` de Dixon-Coles por máxima verosimilitud sobre el set de entrenamiento.

```bash
.venv\Scripts\python scripts/06_train_score_model.py
```

**Salida**: `data/models/score_model.joblib` (contiene `lambda_model`, `mu_model`, `rho`,
`feature_cols`). Al final imprime RMSE/MAE de validación y un ejemplo de predicción de marcador.

---

## Feature engineering en detalle

### ELO dinámico (`src/features/elo.py`)
- Rating inicial: 1500 para todos los equipos.
- K-factor adaptativo: 40 (primeros 10 partidos de la temporada), 20 (resto).
- Ventaja de local: +100 puntos ELO en el cálculo de score esperado.
- **Regresión de temporada**: al primer partido de un equipo en un nuevo año calendario, su rating
  regresa un 20% (`ELO_SEASON_REGRESSION`) hacia la media global (1500), para reflejar fichajes,
  cambios de entrenador y evolución de plantilla entre temporadas.
- **Momentum de ELO**: diferencia entre el ELO pre-partido actual y el de 3 partidos atrás
  (`elo_momentum_home`, `elo_momentum_away`), capturando si un equipo está en tendencia ascendente o
  descendente.
- Ratings calculados secuencialmente en orden cronológico — sin fuga de información (leakage).

### xG (Expected Goals) (`src/features/xg.py`)
- Fuente: campo `shot.statsbomb_xg` de los eventos de StatsBomb.
- Agregado por partido y equipo como `xg_home` / `xg_away`, además de tiros y tiros a puerta.
- Requiere haber ejecutado el ETL completo (sin `--skip-events`).
- Si los Parquets de eventos no están disponibles, cae a 0.0.

### Forma reciente (`src/features/form.py`)
- Ventanas: últimos 5 y últimos 10 partidos por equipo.
- Métricas: puntos promedio, goles a favor/en contra promedio, xG promedio.
- Usa `shift(1)` antes de la ventana móvil — sin fuga del propio partido.

### Forma EWMA (calculada en `src/prediction/predictor.py`)
- Media móvil ponderada exponencialmente sobre el historial de los últimos 20 partidos de cada
  equipo, con dos constantes de suavizado configuradas en `config.py`:
  - `EWMA_ALPHA_SHORT = 0.35` (memoria efectiva de ~5 partidos)
  - `EWMA_ALPHA_LONG = 0.18` (memoria efectiva de ~10 partidos)
- Se calcula para puntos, goles a favor/en contra y xG a favor/en contra, tanto en corto (`_s`)
  como en largo plazo (`_l`).

### Head-to-head (`src/features/h2h.py`)
- Historial completo de enfrentamientos directos entre el par de equipos: victorias locales,
  victorias visitantes, empates, total de partidos y % de victorias locales.

### Descanso y contexto de temporada (`src/features/pipeline.py`)
- `days_rest_home` / `days_rest_away`: días desde el último partido de cada equipo.
- `season_progress`: progreso de la temporada (0–1) según la jornada (`match_week`).
- `days_since_season_start`: días transcurridos desde el inicio de la temporada.

### Decaimiento temporal de muestras (`src/features/time_decay.py`)
- Fórmula: `w(t) = exp(-ln(2) / T_half * Δt)`.
- Con `TIME_DECAY_HALF_LIFE_DAYS = 730`: un partido de hace 2 años recibe la mitad del peso que uno
  jugado hoy.
- Estos pesos se pasan como `sample_weight` a XGBoost/LightGBM durante el entrenamiento, para que
  los datos recientes influyan más en los coeficientes aprendidos.
- La fecha de referencia usada al construir `training_set.parquet` es el `TRAIN_CUTOFF_YEAR`, para
  que los pesos sean fijos y reproducibles.

### Lista completa de features (`FEATURE_COLS` en `src/features/pipeline.py`)

| Grupo | Ejemplos |
|---|---|
| ELO (estático + momentum) | `elo_home_pre`, `elo_away_pre`, `elo_diff_pre`, `elo_momentum_home`, `elo_momentum_away` |
| Forma rodante (5 y 10) | `form_pts_5_home`, `form_gf_10_away`, `form_xgf_5_home` |
| Forma EWMA (corta y larga) | `form_ewma_pts_s_home`, `form_ewma_xgf_l_away` |
| xG y tiros | `xg_home`, `xg_away`, `shots_home`, `shots_on_target_home` |
| Head-to-head | `h2h_home_wins`, `h2h_home_win_pct`, `h2h_total` |
| Descanso / temporada | `days_rest_home`, `season_progress`, `days_since_season_start` |

---

## Modelos

### Ensemble de clasificación 1X2 (`src/models/train.py`, `src/models/ensemble.py`)

```
XGBoost  ─┐
           ├─► probabilidades ─► LogisticRegression (meta) ─► P(1X2) final
LightGBM ─┘
```

- Ambos modelos base (`XGBClassifier`, `LGBMClassifier`) se calibran individualmente con
  `CalibratedClassifierCV` (método `isotonic`, `cv=5`) antes de apilarse.
- El meta-learner (`LogisticRegression`) se entrena sobre la concatenación de las probabilidades de
  ambos modelos base (`_stack_features`), usando el conjunto de validación.
- Si el meta-learner no está ajustado, `StackingEnsemble` cae a un promedio simple de ambas
  probabilidades como fallback.
- Persistencia vía `joblib` en `data/models/ensemble.joblib` (incluye `feature_cols`).

### Modelo de marcador — Dixon-Coles (`src/models/score_model.py`, `src/models/dixon_coles.py`)

Corrige la sobreestimación que un Poisson bivariado estándar (independiente) comete en los
marcadores bajos (0-0, 0-1, 1-0, 1-1):

```
P(X=i, Y=j) = τ(i,j,λ,μ,ρ) · Pois(λ,i) · Pois(μ,j)

τ(0,0) = 1 - λμρ
τ(0,1) = 1 + λρ
τ(1,0) = 1 + μρ
τ(1,1) = 1 - ρ
τ(i,j) = 1   para i+j ≥ 2 (fuera de la esquina 2x2)
```

Flujo de entrenamiento (`train_score_model`):
1. Dos `XGBRegressor` (300 árboles, `max_depth=4`, `learning_rate=0.05`) predicen goles esperados
   del local (`λ`) y del visitante (`μ`), usando las mismas `FEATURE_COLS` y los `sample_weight`
   de decaimiento temporal.
2. El parámetro `ρ` se estima por máxima verosimilitud (`scipy.optimize.minimize_scalar`, acotado
   en `[-0.5, 0]`) sobre los goles reales y las predicciones `λ`/`μ` del set de entrenamiento.
3. `ScorePredictor.predict(X)` genera la matriz `dixon_coles_matrix(λ, μ, ρ, max_goals=10)`
   (11×11, normalizada a 1.0) y deriva:
   - `top_scores`: los 5 marcadores más probables.
   - `over_2_5`: probabilidad de más de 2.5 goles totales.
   - `btts`: probabilidad de que ambos equipos anoten.
   - `score_matrix`: la matriz completa `P(home=i, away=j)`.

Persistencia en `data/models/score_model.joblib`.

### Evaluación (`src/models/evaluate.py`)
Calcula Brier Score, Log-Loss y ROI simulado sobre el conjunto de validación temporal.

---

## API REST

Arranque:

```bash
.venv\Scripts\python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Documentación interactiva en `http://localhost:8000/docs`.

Al arrancar (`lifespan`), la API carga en memoria el `Predictor` singleton (`Predictor.get()`), que
a su vez carga el ensemble, el modelo de marcador y reconstruye el estado histórico de ELO/momentum
recorriendo `training_set.parquet`.

CORS habilitado para `http://localhost:3000` (métodos `GET`, `POST`).

### `GET /health`
Chequeo de vida.

```json
{ "status": "ok", "model_loaded": true }
```

### `GET /teams`
Lista todos los equipos presentes en la base de datos histórica (StatsBomb), consultando
`data/db/football.duckdb` directamente (equipos locales + visitantes, deduplicados).

```json
{ "teams": [{ "id": 217, "name": "Barcelona" }, ...], "count": 512 }
```

### `GET /predict/teams?home_id=217&away_id=220&home_name=Barcelona&away_name=Real+Madrid`

Predice usando IDs de equipo de StatsBomb (útil para partidos históricos o simulaciones sin datos
de Sportmonks).

```json
{
  "fixture_id": null,
  "home_team": "Barcelona",
  "away_team": "Real Madrid",
  "probabilities": {
    "home_win": 0.2337,
    "draw":     0.2435,
    "away_win": 0.5228
  },
  "expected_value": { "home": null, "draw": null, "away": null },
  "implied_market_probs": null,
  "score_prediction": {
    "expected_goals": { "home": 1.12, "away": 1.84 },
    "top_scores": [{ "score": "1-2", "probability": 0.0812 }, "..."],
    "over_2_5": 0.512,
    "btts": 0.548,
    "score_matrix": [["..."]]
  }
}
```

### `GET /predict/{fixture_id}`

Predice un fixture de Sportmonks. Obtiene automáticamente equipos y cuotas, y calcula el EV contra
el mercado.

```json
{
  "fixture_id": 19123456,
  "home_team": "Arsenal",
  "away_team": "Chelsea",
  "probabilities": { "home_win": 0.48, "draw": 0.25, "away_win": 0.27 },
  "expected_value": { "home": 0.12, "draw": -0.08, "away": -0.19 },
  "implied_market_probs": { "home": 0.43, "draw": 0.27, "away": 0.30 },
  "score_prediction": { "...": "..." }
}
```

Errores: `502` si falla la API de Sportmonks, `422` si no se pueden identificar los equipos local/
visitante en el fixture.

### `GET /upcoming?league_ids=8,564&days=3`

Todos los fixtures próximos con sus predicciones. Devuelve una lista de objetos de predicción, cada
uno con el campo adicional `date` (fecha del fixture). Si no hay fixtures (fuera de temporada o
error de API), devuelve una lista vacía con un campo `warning` describiendo la causa, en lugar de
fallar.

```json
{ "count": 2, "fixtures": [{ "date": "2026-03-01T15:00:00Z", "...": "..." }], "warning": null }
```

---

## Esquema de base de datos

DuckDB (`data/db/football.duckdb`), inicializado en `src/data/db/duckdb.py`:

| Tabla | Descripción | Clave primaria |
|---|---|---|
| `competitions` | Competiciones y temporadas de StatsBomb | `(competition_id, season_id)` |
| `matches` | Partidos históricos completos (fecha, equipos, marcador, jornada, estadio) | `match_id` |
| `lineups` | Alineaciones por partido y jugador (tarjetas, posiciones) | — |
| `sportmonks_teams` | Mapeo entre IDs de equipo de Sportmonks y StatsBomb | `sm_team_id` |

---

## Cliente Sportmonks

`src/data/sportmonks/client.py` implementa `SportmonksClient`:

- **Rate limiting**: `TokenBucket` thread-safe, calibrado a `SPORTMONKS_RATE_LIMIT` (60
  peticiones/minuto por defecto) con capacidad de ráfaga de 10 tokens.
- **Reintentos**: decorador `tenacity.retry` con backoff exponencial (hasta 4 intentos, espera
  entre 1 y 30s) ante `HTTPStatusError` o `TimeoutException`.
- **429 Too Many Requests**: respeta el header `Retry-After` antes de reintentar.
- **Paginación**: `paginate()` recorre automáticamente todas las páginas de un endpoint.
- Requiere `SPORTMONKS_API_TOKEN` configurado en `.env`; lanza `ValueError` si falta.
- Soporta uso como context manager (`with SportmonksClient() as client: ...`).

`src/data/sportmonks/endpoints.py` expone `FootballEndpoints` (fixtures, cuotas, livescores) y
`src/data/sportmonks/sync.py` contiene la lógica de sincronización y `extract_implied_probs_from_odds`
para derivar probabilidades implícitas del mercado a partir de las cuotas.

> **Nota de buenas prácticas Sportmonks** (ver `info.md`, documentación externa del proveedor): se
> recomienda usar `filters=populate` para la carga inicial masiva, `filters=idAfter:<id>` para
> sincronización incremental, cachear localmente entidades estáticas (`types`, `states`, `countries`,
> etc.) para reducir `include`s, y separar los `include`s pesados (`trends`, `lineups.details`,
> `periods.statistics`) del polling principal de `livescores` para evitar timeouts.

---

## Configuración (`config.py`)

Variables centrales (con valores por defecto):

| Categoría | Variable | Valor |
|---|---|---|
| Rutas | `STATSBOMB_DIR`, `DATA_DIR`, `DB_PATH`, `FEATURES_DIR`, `MODELS_DIR` | relativas a `ROOT` |
| Sportmonks | `SPORTMONKS_TOKEN` | desde `.env` (`SPORTMONKS_API_TOKEN`) |
| Sportmonks | `SPORTMONKS_BASE_URL` | `https://api.sportmonks.com/v3/football` |
| Sportmonks | `SPORTMONKS_RATE_LIMIT` | 60 req/min |
| ETL | `ETL_WORKERS`, `ETL_BATCH_SIZE` | 4, 100 |
| ELO | `ELO_INITIAL`, `ELO_K_EARLY`, `ELO_K_LATE`, `ELO_HOME_ADVANTAGE` | 1500, 40, 20, 100 |
| ELO | `ELO_SEASON_REGRESSION` | 0.20 |
| Forma | `FORM_WINDOW`, `FORM_WINDOW_LONG` | 5, 10 |
| Modelo | `TRAIN_CUTOFF_YEAR`, `RANDOM_SEED` | 2022, 42 |
| Modelo | `TARGET_CLASSES` | `["home_win", "draw", "away_win"]` |
| Decaimiento temporal | `TIME_DECAY_HALF_LIFE_DAYS` | 730 (2 años) |
| Forma EWMA | `EWMA_ALPHA_SHORT`, `EWMA_ALPHA_LONG` | 0.35, 0.18 |
| API | `API_HOST`, `API_PORT` | `0.0.0.0`, 8000 |

Las credenciales sensibles (`SPORTMONKS_API_TOKEN`) se cargan desde un archivo `.env` (excluido de
git vía `.gitignore`) usando `python-dotenv`.

---

## Métricas de validación

Sobre 1,060 partidos fuera de muestra (2023–2025), split temporal (entrenamiento ≤ 2022):

| Métrica | Score | Referencia |
|---|---|---|
| Brier Score | 0.1858 | < 0.22 (experto humano) |
| Accuracy | 55.6% | 33% (aleatorio), ~45% (naive) |
| Log-Loss | 0.9446 | — |

El modelo de marcador (`06_train_score_model.py`) reporta adicionalmente RMSE y MAE de goles
esperados (local/visitante) y el valor estimado de `ρ` (Dixon-Coles) sobre el mismo split.

---

## Fuentes de datos

| Fuente | Cobertura | Tamaño |
|---|---|---|
| [StatsBomb Open Data](https://github.com/statsbomb/open-data) | 4,235 partidos, 25+ competiciones, 1958–2025 | 12.8 GB (eventos) |
| [Sportmonks API v3](https://www.sportmonks.com) | Fixtures en vivo, cuotas, estadísticas | API (requiere token) |

---

## Roadmap

- [ ] Ejecutar el ETL completo de eventos para habilitar features de xG reales en todos los
      partidos (ganancia esperada de +2–3% en accuracy)
- [ ] Integrar cuotas históricas de Sportmonks para backtesting de ROI realista
- [ ] Añadir PPDA (Passes Allowed Per Defensive Action) como feature de intensidad de presión
- [ ] Añadir features a nivel de jugador: impacto de ausencia de jugadores clave vía datos de
      alineación
- [ ] Endpoint de explicabilidad SHAP: `GET /explain/{fixture_id}`
- [ ] Capa de caché Redis para el feature store en vivo
- [ ] Exponer el modelo de marcador (Dixon-Coles) y sus métricas de validación en la documentación
      OpenAPI de la API
