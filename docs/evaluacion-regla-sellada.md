# Regla de evaluación sellada (escrita ANTES de medir)

Fecha de sellado: 2026-12-25. Este documento se commitea antes de cualquier
entrenamiento o medición. Ninguna cifra de este repositorio puede publicarse
en el README u otro documento si no sale de una corrida que siga esta regla.
Cualquier cambio posterior a esta regla debe hacerse en un commit aparte,
explicado, y **no** puede usarse para reinterpretar una corrida ya hecha.

## 0. Afirmación que se evalúa

El README (commit `f3f8dca`) afirma, sobre «1,060 out-of-sample matches,
2023–2025»: Brier 0.1858, accuracy 55.6 %, log-loss 0.9446. En el repositorio
no hay datos, modelos ni registro de corrida que lo respalden (todo está en
`.gitignore`). Esta regla define cómo se intenta reproducir y cuándo se
considera reproducida.

## 1. Datos

- Fuente: StatsBomb open-data, **commit fijado**
  `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb` (2026-09-07). Solo nivel partido:
  `data/competitions.json` y `data/matches/**/*.json`. Se descarga en el
  runner de GitHub Actions; no se sube al repositorio (licencia de StatsBomb:
  uso con atribución, sin redistribución).
- Se usan todos los partidos con `home_score` y `away_score` no nulos, de
  todas las competiciones y ambos géneros (igual que el pipeline original).
- No se usan eventos (xG, tiros). Las features de xG del pipeline original
  quedan fuera de esta evaluación (ver §3).
- Etiqueta 1X2: 0 = gana local, 1 = empate, 2 = gana visitante, a partir del
  marcador final que publica StatsBomb (incluye prórroga cuando la hubo; los
  penaltis no cuentan). Límite declarado: en eliminatorias con prórroga la
  etiqueta no es el 1X2 a 90 minutos.
- Orden temporal canónico: `(match_date, kick_off con nulos al final, match_id)`.

## 2. Partición temporal fuera de muestra

| Conjunto   | Fechas (inclusive)          | Uso |
|------------|-----------------------------|-----|
| Train      | hasta 2021-12-31            | ajuste de modelos base |
| Validación | 2022-01-01 → 2022-12-31     | ajuste del meta-learner de stacking (y nada más) |
| Test       | 2023-01-01 → 2025-12-31     | **solo** medición final, una vez |

- Los modelos sin etapa de stacking (línea base ingenua, ELO-logit) se ajustan
  con train + validación (todo ≤ 2022-12-31).
- Ningún parámetro (pesos, calibración, meta-learner, estandarización,
  frecuencias de clase) se ajusta con partidos del test.
- No hay búsqueda de hiperparámetros: se usan los ya presentes en
  `src/models/train.py` (XGBoost/LightGBM 500 árboles, profundidad 5,
  lr 0.05, subsample/colsample 0.8, calibración isotónica cv=5 dentro de
  train). Semilla fija 42 en todo (modelos, bootstrap).
- Pesos de decaimiento temporal: referencia = último día del conjunto con el
  que se ajusta el modelo (2021-12-31 para modelos base del ensemble).

### Regla de no-fuga para features

Toda feature de un partido debe calcularse solo con información disponible
antes de su pitido inicial, es decir, con resultados de partidos
estrictamente anteriores en el orden temporal canónico. Las features
«online» (ELO, forma, H2H, descanso) sí incorporan resultados del periodo de
test a medida que ocurren, porque se conocen antes del siguiente partido;
eso no es fuga.

### Auditoría de fuga del pipeline original (y decisión)

| Punto | Hallazgo en `f3f8dca` | Decisión |
|---|---|---|
| `xg_home`, `xg_away`, `shots_*`, `shots_on_target_*` | Son estadísticas **del propio partido a predecir** y estaban en `FEATURE_COLS`. Con eventos cargados, fuga directa del resultado. | **Excluidas** de las features. |
| Meta-learner del stacking | `StackingEnsemble.fit(X_val, y_val)` se ajusta sobre el mismo conjunto 2023-2025 en el que se reportan las métricas. | **Corregido**: se ajusta solo en validación 2022. |
| `season_progress` | `match_week / max(match_week)` de la temporada: usa el máximo de jornadas de partidos futuros. Además agrupa por `season_id`, que StatsBomb comparte entre competiciones. | **Excluida**. |
| `days_since_season_start` | Mínimo de fecha por `season_id` (mezcla competiciones). El mínimo es ≤ fecha del partido: no es fuga, pero está mal agrupado. | Se agrupa por `(competition_id, season_id)`. |
| ELO (`elo_*_pre`, momentum) | Se registra el ELO antes de actualizar con el partido. Sin fuga. | Se mantiene; test de regresión. |
| Forma (rolling/EWMA) | `shift(1)` antes de la ventana, por equipo. Sin fuga. | Se mantiene; test de regresión. |
| H2H | Solo encuentros previos. Sin fuga. | Se mantiene; test de regresión. |
| Días de descanso | Partido anterior del equipo. Sin fuga. | Se mantiene. |
| Normalización | Los árboles no normalizan; `fill_null(0)`. El ELO-logit estandariza con media/desv. de su conjunto de ajuste. | Sin fuga. |
| Calibración isotónica | `CalibratedClassifierCV(cv=5)` dentro de train. Sin acceso al test. | Se mantiene (los folds internos no son temporales: límite declarado). |
| `simulate_roi` | ROI de Kelly contra cuotas ficticias uniformes (1/3): no mide nada real. | Fuera de alcance; se elimina (ver README). |

## 3. Modelos que se miden

Líneas base:

- **B0 uniforme**: (1/3, 1/3, 1/3). Referencia.
- **B1 ingenua (línea base primaria)**: frecuencias de clase 1/X/2 de todos los
  partidos ≤ 2022-12-31, la misma probabilidad para todo partido del test.
- **Mercado**: no se incluye. El test es mayoritariamente torneos de
  selecciones y ligas femeninas/MLS/NWSL para las que no hay un fichero
  público de cuotas históricas descargable sin credenciales que cubra el
  conjunto; la API de cuotas del repositorio (Sportmonks) exige token y queda
  fuera. No se inventan cuotas.

Candidatos:

- **C1 ELO-logit**: regresión logística multinomial sobre `elo_diff_pre`,
  ajustada con ≤ 2022-12-31.
- **C2 ensemble corregido**: la arquitectura del README (XGBoost + LightGBM
  calibrados + meta-learner logístico) con las features sin fuga del §2, bases
  en train y meta-learner en validación.

Diagnóstico (nunca adoptable):

- **D1 original tal cual**: el procedimiento de `f3f8dca` (bases con ≤ 2022,
  meta-learner ajustado sobre el test, features originales disponibles a
  nivel partido). Solo para cuantificar el efecto de la fuga del
  meta-learner.

## 4. Métricas (sobre el test)

Con N partidos, probabilidades p_ik y etiqueta one-hot o_ik, k ∈ {1, X, 2}:

- **Brier (métrica primaria)** — definición idéntica a `src/models/evaluate.py`
  de `f3f8dca`, la única con la que 0.1858 es comparable:
  `Brier = (1/N) Σ_i (1/3) Σ_k (p_ik − o_ik)²` (media sobre las 3 clases).
  También se reporta la versión suma `Brier_sum = 3 · Brier` (rango 0–2).
- **Log-loss**: `−(1/N) Σ_i ln p_i,y_i`, con p recortada a [1e-15, 1].
- **Accuracy**: proporción con `argmax_k p_ik = y_i` (empates de argmax: menor k).
- **Calibración**: ECE por clase con 10 bins de igual anchura en [0, 1],
  `ECE_k = Σ_b (n_b/N)·|media(p_bk) − media(o_bk)|`, se reporta cada clase y la
  media de las tres; y tabla de fiabilidad por deciles de P(local).
- Incertidumbre: bootstrap pareado de partidos del test, 2000 réplicas,
  semilla 42, IC 95 % por percentiles, para las diferencias de Brier.
- Se reporta n de cada conjunto y la distribución de clases del test, y un
  desglose descriptivo por competición (no se usa para decidir).

## 5. Umbral de adopción (fijado a priori)

1. Un candidato C **supera la línea base** si, en el test,
   `ΔBrier = Brier(C) − Brier(B1) ≤ −0.002` **y** el extremo superior del
   IC 95 % bootstrap de ΔBrier es < 0 **y** su log-loss no es peor que el de B1.
2. Si C1 y C2 superan la línea base, se adopta C2 solo si C2 supera a C1 con
   el mismo criterio (ΔBrier ≤ −0.002, IC superior < 0, log-loss no peor);
   si no, se adopta C1 (más simple).
3. Si ninguno la supera: **veredicto negativo**, no se adopta modelo, y el
   README lo dice con las cifras medidas.
4. No se cambian umbrales, partición, features ni candidatos después de ver
   el test. Si un defecto de código obliga a re-ejecutar, se documenta el
   defecto, su test de regresión y las dos corridas.

## 6. Veredicto sobre la afirmación del README

La afirmación (Brier 0.1858, accuracy 55.6 %, log-loss 0.9446) se considera
**reproducida** solo si C2 en el test cumple `|Brier − 0.1858| ≤ 0.005` y
`|accuracy − 0.556| ≤ 0.02`. Como el conjunto de StatsBomb ha crecido desde
que se escribió (el n no será 1.060), una coincidencia aproximada se reporta
como tal. En cualquier otro caso se considera **no reproducida**, y el README
se corrige: se retiran las cifras y se sustituyen por las medidas aquí, con
partición, n, definición de Brier y enlace a la corrida y su artefacto.

## 7. Ejecución

- GitHub Actions, workflow `.github/workflows/evaluate.yml`
  (`workflow_dispatch` y `pull_request`): descarga el commit fijado de
  open-data (solo nivel partido), ejecuta tests, entrena y evalúa con
  `scripts/07_sealed_evaluation.py`, y sube como artefacto `metrics.json`,
  `metrics.md` y la calibración.
