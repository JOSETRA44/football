# Resultados del experimento walk-forward (solo datos < 2023)

Regla: [`experimento-walkforward-regla.md`](experimento-walkforward-regla.md),
sellada en el commit `972174e` (subido antes que el código que mide), sin
cambios después (lo verifica el workflow; SHA-256 `ff2f5624…c8f2`).

Corrida: <https://github.com/JOSETRA44/football/actions/runs/53021154919>
(artefacto `walkforward-experiment`: `walkforward.json`, `walkforward.md`).
Código medido: commit `cedc9af`. Las corridas posteriores de esta rama solo añaden documentación y se comprobó que la corrida 53021797016 da las mismas tablas a 4 decimales y el mismo veredicto (diferencias ≤ 1,2e-16, ruido de coma flotante entre runners).

## Datos

StatsBomb `4b73468`: 3.961 partidos con marcador. Se descartan los 1.060
desde el 2023-01-01 antes de construir features (último partido usado:
2022-12-18). El ELO de V0 es idéntico al del pipeline servido (máx. |Δ| = 0).
Unión de pliegues 2018–2022: **n = 900** (402 victorias locales / 178 empates /
320 victorias visitantes; 262 en competiciones internacionales). Por pliegue
(n de ajuste → n evaluado): 2018 2.001→193, 2019 2.194→190, 2020 2.384→120,
2021 2.504→204, 2022 2.708→193.

## Métricas (unión de pliegues, n = 900)

ΔBrier = Brier(variante) − Brier(V0); bootstrap pareado, 2000 réplicas,
semilla 42. El IC de la regla es el del 99,17 % (Bonferroni, 6 comparaciones).

| Variante | Brier | Log-loss | Accuracy | ΔBrier | IC 95 % | IC 99,17 % |
|---|---|---|---|---|---|---|
| V0 ELO-logit servido (línea base) | 0.1830 | 0.9298 | 57.2 % | — | — | — |
| V1 sin regresión anual | 0.1830 | 0.9307 | 56.6 % | −0.0000 | [−0.0008, +0.0008] | [−0.0012, +0.0010] |
| V2 K ×1,5 | 0.1825 | 0.9274 | 57.0 % | −0.0005 | [−0.0012, +0.0001] | [−0.0014, +0.0004] |
| **V3 K × margen de goles** | **0.1804** | **0.9184** | **58.3 %** | **−0.0027** | [−0.0035, −0.0018] | **[−0.0038, −0.0015]** |
| V4 sede neutral (internacional) | 0.1865 | 0.9474 | 57.4 % | +0.0034 | [+0.0006, +0.0064] | [−0.0004, +0.0075] |
| V5 V0 + forma 5 partidos | 0.1809 | 0.9218 | 58.4 % | −0.0021 | [−0.0041, −0.0001] | [−0.0049, +0.0005] |
| V6 V0 + diferencia ELO al cuadrado | 0.1830 | 0.9311 | 57.4 % | −0.0000 | [−0.0006, +0.0005] | [−0.0008, +0.0007] |

Descriptivo (no decide): V3 tiene menor Brier que V0 en los 5 pliegues
(2018 0.1894 frente a 0.1921; 2019 0.1651 frente a 0.1682; 2020 0.1641 frente a 0.1681; 2021 0.1899 frente a 0.1909;
2022 0.1864 frente a 0.1895).

## Veredicto según la regla

- n = 900 ≥ 300: hay veredicto (§5.1).
- Solo **V3** cumple §5.2: ΔBrier −0.0027 ≤ −0.002, extremo superior del IC
  99,17 % −0.0015 < 0, log-loss 0.9184 ≤ 0.9298. V5 mejora el Brier en
  −0.0021, pero su IC 99,17 % cruza el 0 y no gana. V4 empeora.
- Resultado: **candidata V3, no adoptada** (§5.5). El modelo servido
  (`models/elo_logit_sealed.json`, ruta de la API) no cambia; el workflow
  comprueba que esta rama no toca esos ficheros.

## Qué no prueba esto

- No dice nada del test sellado 2023→2025-07-27, que no se ha leído. Los datos
  ≤ 2022 tienen otra composición (más fútbol masculino de clubes; el test es
  73 % ligas femeninas de clubes), así que la mejora puede no trasladarse.
- Sustituir el modelo servido exigiría una decisión de la responsable y una
  medición confirmatoria única de V3 en el test sellado, con su regla escrita
  antes. Este experimento no la hace.
- Sin línea base de mercado. Los ELO servidos siguen congelados a 2025-07-27.
- Nota de CI: en cada PR, el workflow `tests-and-sealed-evaluation` vuelve a
  ejecutar la evaluación del PR #1 (C1/C2, código sin cambios). Ninguna
  variante de este experimento se evalúa allí.
