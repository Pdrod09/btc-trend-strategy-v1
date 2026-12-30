# Project State — Medias_Bitcoin2026

## Posição Atual
- **Fase atual**: **Fase 6 concluída (`81` execuções registradas em `registro_de_testes.csv`)** → aguardando confirmação para iniciar **Fase 7 (Estatística)**.
- **Repositório**: `https://github.com/Pdrod09/btc-trend-strategy-v1` (público, `origin` configurado).
- **Última atualização**: 2026-12-29

## Achados-Chave da Etapa 6 (OOS)
- `WF_Principal_VT40_015`: Sharpe `0,567` (CAGR `17,67%`, MaxDD `-54,98%`).
- `WF_CruzamentoPuro_VT40_015`: Sharpe **`0,766`** (CAGR `24,90%`, MaxDD `-60,79%`, 108 ops, arrasto `2,10 p.p.`).
- `Ensemble_30Pares_VT40_015`: Sharpe **`0,695`** (CAGR `20,25%`, MaxDD **`-40,88%`**, arrasto `0,92 p.p.`).
- `WF_CorteFixo_VT40_015`: par `15/50`, Sharpe `0,538`.
- `WF_EMA_VT40_015`: `0,426`; `WF_Persistente3d`: `0,495`; `WF_Fixo100`: `0,492`; `Kelly 0,25/0,50`: `0,331`/`0,443`.
- Altcoins sem reotimizar: `ETH 0,406`, `XRP 0,279`, `LTC 0,171`.
- Exploratórios: `Lag=2` derruba Sharpe para `0,308`; `VolTarget 20–60%`: `0,615 / 0,497 / 0,567 / 0,592 / 0,650`.
- **Critério paper trading**: modelo principal **não** passou; **2 variantes secundárias** passaram (`WF_CruzamentoPuro_VT40_015` com `+0,235` vs. VT40 e `Ensemble_30Pares_VT40_015` com `+0,163` vs. VT40) → candidata **`WF_CruzamentoPuro_VT40_015` marcada como EXPLORATÓRIA** (a confirmar significância na Etapa 7).
