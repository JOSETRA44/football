# Experimento walk-forward de variantes ELO/features: regla sellada (escrita ANTES de medir)

Fecha de sellado: 2026-12-31. Este documento se commitea solo, antes del código
que mide y antes de cualquier corrida con datos reales. No se cambia después
de ver resultados; si un defecto de código obliga a re-ejecutar, se documenta
el defecto, su test de regresión y ambas corridas (igual que
`evaluacion-regla-sellada.md` §5.4).

## 0. Pregunta

¿Alguna variante ELO/features mejora al ELO-logit servido (C1, adoptado por
`evaluacion-regla-sellada.md`), medido **solo con datos anteriores a 2023**?

## 1. Datos y frontera dura

- StatsBomb open-data, commit fijado `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`,
  solo nivel partido, mismo filtrado que la evaluación sellada (primer registro
  por `match_id`, marcador no nulo).
- **Antes de construir cualquier feature se descartan todos los partidos con
  `match_date ≥ 2023-01-01`.** El script lo comprueba con una aserción. El test
  sellado (2023-01-01 → 2025-07-27, n=1.060) **no se lee, no se mide y no se
  usa para elegir**.
- Metadato de competición permitido: `competition_international` de
  `data/competitions.json` (se conoce antes del partido). Si el campo falta,
  el script falla.

## 2. Validación walk-forward

- Pliegues fijos: años naturales **2018, 2019, 2020, 2021 y 2022**.
- En el pliegue Y, cada modelo se ajusta con todos los partidos de fecha
  `< Y-01-01` y se evalúa en los partidos de Y. El código comprueba con
  aserciones que el conjunto de ajuste es estrictamente anterior al de
  evaluación.
- Las features «online» (ELO, forma) se calculan sobre la serie completa
  anterior a 2023 usando solo partidos estrictamente anteriores a cada uno, como
  en la evaluación sellada; eso no es fuga.
- Métricas sobre la **unión** de los cinco pliegues (n = partidos de
  2018–2022). Se informa además n y métricas por pliegue (descriptivo, no
  decide).

## 3. Línea base y variantes (lista cerrada)

Todas son regresiones logísticas multinomiales con el procedimiento del
ELO-logit servido: cada feature estandarizada con media/desv. del conjunto de
ajuste, `LogisticRegression(max_iter=1000, random_state=42)`, C=1,
sin pesos; nulos → 0 (como `xy` del pipeline).

| Id | Cambio respecto a V0 | Features del logit |
|---|---|---|
| **V0** línea base | ELO servido (inicio 1500, K 40/20, +100 local, regresión 20 % al cambiar de año) | `elo_diff_pre` |
| V1 | Sin regresión anual (0 %) | `elo_diff_pre` |
| V2 | K ×1,5 (60/30) | `elo_diff_pre` |
| V3 | K multiplicado por margen de goles: G=1 si \|dif\|≤1, 1,5 si 2, (11+\|dif\|)/8 si ≥3 | `elo_diff_pre` |
| V4 | Sede neutral: sin +100 local en el ELO cuando `competition_international` | `elo_diff_pre`, `neutral` |
| V5 | ELO de V0 + forma de 5 partidos | `elo_diff_pre`, `form_pts_5_home/away`, `form_gf_5_home/away`, `form_ga_5_home/away` |
| V6 | ELO de V0 + término cuadrático (empates entre equipos parejos) | `elo_diff_pre`, `elo_diff_pre²` |

V0 se reajusta en cada pliegue igual que las variantes. Los parámetros servidos
(`models/elo_logit_sealed.json`, ajustados con ≤ 2022) **no** se usan aquí:
incluyen los años de validación. El código verifica que el ELO de V0 es
idéntico a `elo_diff_pre` del pipeline servido (diferencia máxima 0).

Prohibido en cualquier variante: estadísticas del propio partido (`xg_*`,
`shots_*`, `shots_on_target_*`), `season_progress` y cualquier ajuste sobre el
conjunto que se evalúa (fugas corregidas en el PR #1); hay tests de regresión.

## 4. Métricas

- Primaria: Brier medio sobre las 3 clases (definición de
  `src/evaluation/metrics.py`), sobre la unión de pliegues.
- Secundarias: log-loss y accuracy.
- Incertidumbre: bootstrap pareado por partidos de ΔBrier = Brier(Vk) − Brier(V0),
  2000 réplicas, semilla 42. Con 6 comparaciones se usa corrección de
  Bonferroni: intervalo de percentiles al **99,17 %** (α = 0,05/6). También se
  reporta el IC 95 % (informativo).

## 5. Regla de decisión (fijada a priori)

1. Si la unión de pliegues tiene menos de 300 partidos: **sin veredicto por
   falta de potencia**, ninguna variante gana.
2. Una variante Vk **gana a V0** si: ΔBrier ≤ −0,002 **y** extremo superior del
   IC 99,17 % < 0 **y** log-loss(Vk) ≤ log-loss(V0).
3. Si varias ganan, la candidata es la de menor Brier; empate a 4 decimales →
   la de menos features, luego la de menor Id.
4. Si ninguna gana: **resultado negativo**: V0 (el modelo servido) se mantiene,
   y se informa así con las cifras.
5. Ganar aquí **no adopta nada**. Una candidata solo podría sustituir al modelo
   servido tras una decisión posterior de la responsable y una medición
   confirmatoria única en el test sellado, que este experimento no hace. El
   modelo servido (`models/elo_logit_sealed.json`, ruta de la API) no cambia en
   este experimento.

## 6. Ejecución

GitHub Actions (`.github/workflows/walkforward-experiment.yml`): descarga el
commit fijado (solo partidos y competiciones), ejecuta
`scripts/09_walkforward_experiment.py` y sube `walkforward.json` /
`walkforward.md` como artefacto. El informe registra el SHA-256 de este
documento.

## 7. Límites declarados de antemano

- Los datos ≤ 2022 son una selección muy distinta del test (más fútbol
  masculino de clubes; el test es 73 % ligas femeninas de clubes): una mejora
  en 2018–2022 no garantiza mejora en el test.
- Sin línea base de mercado.
- ELO congelados a 2025-07-27 en el servicio (StatsBomb es la única fuente);
  no afecta a este experimento, que termina en 2022.
- `competition_international` aproxima «sede neutral»: los anfitriones juegan
  en casa y las finales de clubes en sede neutral no se marcan.
