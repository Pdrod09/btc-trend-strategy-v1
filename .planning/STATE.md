# Project State — Medias_Bitcoin2026

## Posição Atual
- **Fase atual**: **Fase 7 concluída** (validação cruzada NW vs `statsmodels` com erro `< 1e-18`) → aguardando confirmação para iniciar **Fase 8 (8 gráficos PNG + `relatorio.pdf` em português UTF-8)**.
- **Repositório**: `https://github.com/Pdrod09/btc-trend-strategy-v1` (público, `origin` configurado).
- **Última atualização**: 2026-12-29

## Vereditos Formais (OOS `2018-04-07` a `2026-12-28`)
- **H1 — REJEITADA**: alfa anualizado `+3,17%`, `beta = 0,418`, `t = 0,362`, `p_uni = 0,359` (`lags_nw = 11`).
- **H2 — REJEITADA**: MaxDD `-54,98%` vs. `-43,74%` (`BTC_ExpMedia_RebalSP500_0`).
- **H3 — APROVADA**: **`26/30`** pares com alfa > 0 no OOS (**`2/30`** com `p < 0,05`); completo (informativo): **`29/30`** (**`10/30`** com `p < 0,05`).
- **H4 — REJEITADA**: `ΔSharpe = -0,199`, `IC 90% = [-0,614, +0,219]` (`b = 2,4`).
- **SPA de Hansen (30 pares, B=10.000)**: vs `BTC_VT40` `p_consistent = 0,531` (`T = 0,799`); vs `DTB3` `p_consistent = 0,012` (`T = 2,572`).
- **DSR**:
  - `WF_Principal_VT40_015`: `N=81 → 0,407`, `N_eff=1,64 → 0,938` (curtose bruta `24,04`).
  - `WF_CruzamentoPuro_VT40_015`: `N=81 → 0,641`, `N_eff=1,64 → 0,985` (curtose bruta `19,10`).
  - `Ensemble_30Pares_VT40_015`: `N=81 → 0,557`, `N_eff=1,64 → 0,975` (curtose bruta `15,95`).
- **Paper trading (Etapa 9)**: `WF_CruzamentoPuro_VT40_015` atende ao critério numérico (`0,766` > todos os 3 benchmarks), porém **não é estatisticamente significativa** (todos os IC 90% cruzam zero) → será gerada marcada como **EXPLORATÓRIA**.
