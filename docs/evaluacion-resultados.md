# Resultados de la evaluación sellada

Regla: [`evaluacion-regla-sellada.md`](evaluacion-regla-sellada.md), commit
`75aa59b`, anterior a cualquier medición.

Corrida de referencia: <https://github.com/JOSETRA44/football/actions/runs/51736293611>
(artefacto `sealed-evaluation-results`: `metrics.json`, `metrics.md`,
`test_predictions.csv`). Código medido: commit `13a3dff`.

Corridas previas: la 51736063937 falló en el job de tests (la prueba de humo
con datos sintéticos encontró que el diagnóstico D1 pedía columnas xG
inexistentes). El job de evaluación no llegó a ejecutarse, así que no se vio
ninguna métrica antes de corregirlo.

## Datos y partición

StatsBomb open-data `4b73468`, solo ficheros de partidos: 3.961 partidos con
marcador, 0 ids duplicados. Train ≤ 2021-12-31: n = 2.708. Validación 2022:
n = 193. Test 2023-01-01 → 2025-07-27: n = 1.060 (456 victorias locales,
221 empates, 383 victorias visitantes).

## Métricas en el test

Brier = media sobre las 3 clases (la definición del README original).

| Modelo | Brier | Log-loss | Accuracy | ECE medio |
|---|---|---|---|---|
| B0 uniforme | 0.2222 | 1.0986 | 43.0 % | 0.0832 |
| B1 frecuencias ≤ 2022 (línea base) | 0.2146 | 1.0618 | 43.0 % | 0.0285 |
| C1 ELO-logit | 0.1879 | 0.9539 | 56.0 % | 0.0425 |
| C2 ensemble corregido | 0.1929 | 0.9771 | 54.0 % | 0.0480 |
| D1 procedimiento original (con fuga, diagnóstico) | 0.1881 | 0.9564 | 55.4 % | 0.0306 |

Bootstrap pareado de ΔBrier (2000 réplicas, semilla 42):

| Comparación | ΔBrier | IC 95 % |
|---|---|---|
| C1 − B1 | −0.0266 | [−0.0318, −0.0216] |
| C2 − B1 | −0.0216 | [−0.0259, −0.0172] |
| C2 − C1 | +0.0050 | [+0.0018, +0.0082] |
| D1 − C2 | −0.0048 | [−0.0077, −0.0019] |

## Veredicto según la regla

- C1 y C2 superan la línea base (§5.1). C2 no supera a C1 (es
  significativamente peor), así que **se adopta C1, el ELO-logit** (§5.2).
- Afirmación del README (Brier 0.1858, acc 55.6 %): **no reproducida**. C2
  da 0.1929, a 0.0071 de 0.1858, fuera de la tolerancia de 0.005 (§6). El n
  coincide (1.060). El procedimiento original con fuga (D1) da 0.1881: la
  fuga del meta-learner mejora artificialmente el Brier en 0.0048
  [0.0019, 0.0077].
- Calibración: en las tablas por deciles de `metrics.md`, C1 y sobre todo C2
  sobrestiman la victoria local en los deciles bajos y medios (en torneos, la
  ventaja de local se aplica aunque la sede sea neutral).

## Modelo servido (actualización posterior, sin re-medir)

La API sirve C1 (ELO-logit) con los parámetros `models/elo_logit_sealed.json`,
exportados por la corrida 51788766420 con el mismo código y datos. Esa corrida
reproduce esta: mismas métricas y probabilidades C1 idénticas en las 1.060
filas (diferencia máxima 0,0).

Paridad API ↔ evaluación (`scripts/08_serving_parity.py`, corrida
51789160745, artefacto `serving-parity`): PASS. Parámetros vs reajuste:
máx. |Δ| 5,6e-17. 994 de 1.060 partidos de test se sirven con máx.
|Δ probabilidad| 1,1e-16 y el mismo `elo_diff_pre`. 66 se rechazan con HTTP 422
porque algún equipo no tenía partidos previos (la evaluación les dio ELO 1500).
Descriptivo, sin valor de decisión: en esos 994 partidos C1 da Brier 0,1881,
log-loss 0,9548 y accuracy 55,9 %.

## Pendiente / no probado

No se evaluaron las features de xG basadas en eventos, el modelo de marcador
(Dixon-Coles) ni la ruta en vivo de Sportmonks. No hay línea base de mercado.
