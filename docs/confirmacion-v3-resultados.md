# Resultado de la medición confirmatoria única de V3 en el test sellado

Criterio: [`confirmacion-v3-regla.md`](confirmacion-v3-regla.md), sellado en
el commit `75e5674`, subido solo antes de escribir el código de medición. El
workflow verificó que no cambió (SHA-256 `4eec95ca…f270`).

Corrida (única medición): <https://github.com/JOSETRA44/football/actions/runs/53083796873>.
Artefacto `confirm-v3`: `confirm_v3.json`, `confirm_v3.md`,
`test_predictions_v3.csv`, `elo_logit_v3_model.json`. Código medido: commit
`325c7d5`. El workflow solo se dispara cuando cambian el código de medición o
el propio workflow, así que los commits posteriores de documentación no
vuelven a medir.

## Condición de parada: línea base reproducida

| Comprobación | Resultado |
|---|---|
| n del test | 1.060 |
| Brier del servido en esta corrida | 0.18791968206804044 (|Δ| = 0 frente a la referencia) |
| ELO de la línea base frente al pipeline | máx. |Δ| = 0 |
| Parámetros reajustados frente a `models/elo_logit_sealed.json` | máx. |Δ| = 5,6e-17 |
| Probabilidades C1 frente al fixture de la corrida 51736293611 | máx. |Δ| = 2,2e-16 |

La línea base se reproduce, así que hay veredicto.

## Métricas en el test (2023-01-11 → 2025-07-27, n = 1.060)

Ajuste: n = 2.901 partidos ≤ 2022-12-18.

| Modelo | Brier | Log-loss | Accuracy | ECE medio |
|---|---|---|---|---|
| ELO-logit servido (C1) | 0.1879 | 0.9539 | 56.0 % | 0.0425 |
| V3 (K × margen de goles) | 0.1862 | 0.9471 | 56.2 % | 0.0365 |

ΔBrier (V3 − servido) = **−0.0017**. IC 95 % del bootstrap pareado
[−0.0026, −0.0009] (2000 réplicas, semilla 42).

## Veredicto según el criterio sellado

| Condición | Resultado |
|---|---|
| ΔBrier ≤ −0,002 | **no** (−0.0017) |
| Extremo superior del IC 95 % < 0 | sí (−0.0009) |
| Log-loss no peor | sí (0.9471 ≤ 0.9539) |

**Negativo: V3 no es adoptable. Se mantiene el modelo servido (V0).**

La mejora de V3 es pequeña y su IC excluye el 0, pero no llega al tamaño
mínimo fijado de antemano (0,002). Conforme a la regla, no se sustituye el
modelo. Esta rama no añade candidata ni cambio de modelo, y
`models/elo_logit_sealed.json` y la ruta de la API siguen intactos (el
workflow lo comprobó).

## Límites

- El test es 73 % ligas femeninas de clubes (771/1.060), y la cobertura de
  StatsBomb está muy seleccionada.
- No hay línea base de mercado.
- Los ELO servidos están congelados a 2025-07-27 (StatsBomb es la única
  fuente).
- Las etiquetas usan el marcador final, prórroga incluida.
- Esta es la única medición de V3 en el test. El test ya se ha usado para C1,
  C2 y ahora V3, así que cualquier candidata futura debería medirse con datos
  nuevos posteriores a 2025-07-27 y no con este test.
