# Medición confirmatoria única de V3 en el test sellado: criterio sellado (escrito ANTES de medir)

Fecha de sellado: 2027-01-01. Este documento se commitea y se sube solo, antes
de escribir o ejecutar ningún código que mida el test. No se cambia después.
El workflow comprueba en cada corrida que no ha cambiado desde su commit de
sellado.

Autorización: la responsable del repositorio autorizó el 2026-12-31 fusionar
el PR #3 y medir V3.

## 1. Qué se mide (una sola vez)

- **Candidata V3**: la variante V3 del experimento walk-forward fusionado
  (`docs/experimento-walkforward-resultados.md`, PR #3, main `05d8bb1`). Es el
  ELO servido con K multiplicado por el margen de goles (G = 1 si |dif| ≤ 1,
  1,5 si |dif| = 2, (11+|dif|)/8 si ≥ 3), implementado por
  `EloParams(margin=True)` en `src/experiments/walkforward.py`, sin ningún otro
  cambio.
- **Línea base**: el ELO-logit servido (C1; `models/elo_logit_sealed.json`).
- **Test**: el de `docs/evaluacion-regla-sellada.md`, es decir 2023-01-01 →
  2025-12-31 en los datos StatsBomb `4b73468` (último partido 2025-07-27,
  n = 1.060).

Es la única medición de V3 en el test. No hay segundas corridas para elegir,
no se ajusta nada mirando el test y no se prueba en el test ninguna otra
variante. Si CI falla por infraestructura antes de medir, se relanza el mismo
código sin cambios y se documenta.

## 2. Protocolo: espejo del pipeline servido

Mismo código y mismos pasos que `scripts/07_sealed_evaluation.py` para C1. La
única diferencia es la actualización ELO de V3.

- Mismos datos y mismo filtrado (primer registro por `match_id`, marcador no
  nulo), mismas features (`build_features(with_xg=False)`, `canonical_sort`)
  y misma partición (`temporal_split`).
- ELO «online» en orden cronológico sobre la serie completa: el rating previo
  al partido se registra antes de actualizar con su resultado, exactamente
  como en la evaluación sellada. V3 cambia solo el K de la actualización.
- Logit: `EloLogitModel.fit` (la clase servida) sobre `elo_diff_pre`,
  ajustado solo con partidos < 2023-01-01 (train + validación, n = 2.901).
  No se ajusta nada con el test.
- Prohibido: estadísticas del propio partido (xG, tiros), `season_progress`,
  meta-learner o cualquier ajuste sobre el test (las fugas corregidas en el
  PR #1). Los tests de regresión lo comprueban.

## 3. Condición de parada (antes de cualquier veredicto)

La línea base reproducida en la misma corrida debe coincidir con la servida:

- n del test = 1.060;
- Brier de C1 = 0.18791968206804044 con |Δ| ≤ 1e-9;
- probabilidades C1 iguales a `tests/fixtures/sealed_run_51736293611_c1_test_predictions.csv`
  (máx. |Δ| ≤ 1e-9);
- parámetros reajustados iguales a `models/elo_logit_sealed.json`
  (máx. |Δ| ≤ 1e-9);
- el ELO de la línea base es idéntico al `elo_diff_pre` del pipeline.

Si falla cualquiera de estas comprobaciones: **no hay veredicto**. Se para y se
informa.

## 4. Criterio de adopción

El §5 de `docs/evaluacion-regla-sellada.md` fija cuándo un candidato de
aquella evaluación supera a la línea base y a C1. No fija un criterio para
una medición confirmatoria posterior. Se sella este, que coincide con el
umbral de §5.2:

**V3 es candidata adoptable solo si se cumplen las tres condiciones:**

1. ΔBrier = Brier(V3) − Brier(servido) ≤ −0,002;
2. el extremo superior del IC bootstrap pareado al 95 % de ΔBrier es < 0
   (2000 réplicas por partidos, semilla 42,
   `src/evaluation/metrics.paired_bootstrap_brier_diff`);
3. log-loss(V3) ≤ log-loss(servido).

Brier: media sobre las 3 clases (`src/evaluation/metrics.py`). Se informan
además accuracy, ECE y n.

## 5. Consecuencias

- **Si cumple**: el PR de esta medición añade, en su rama y nunca en main,
  la candidata lista para que la responsable decida: parámetros de V3 y el
  cambio de modelo necesario, con su comprobación de paridad. El modelo
  servido en main no cambia hasta que ella fusione.
- **Si no cumple**: resultado negativo medido. V0 (el servido) se mantiene y
  el PR solo contiene medición e informe.
- En ningún caso se modifican en main `models/elo_logit_sealed.json` ni la
  ruta de la API.

## 6. Límites declarados de antemano

El test es 73 % ligas femeninas de clubes (771/1.060). No hay línea base de
mercado. Los ELO servidos están congelados a 2025-07-27 (StatsBomb es la
única fuente). Las etiquetas usan el marcador final, prórroga incluida.
