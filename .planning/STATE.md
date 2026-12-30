# Project State — Medias_Bitcoin2026

## Posição Atual
- **Fase atual**: **Fase 2 concluída** → aguardando confirmação para iniciar **Fase 3 (Implementação modular)**.
- **Repositório**: `https://github.com/Pdrod09/btc-trend-strategy-v1` (público, `origin` configurado).
- **Especificação**: `especificacao.md` congelada em `2026-12-29` (nenhum backtest executado ainda).
- **Nível de pesquisa**: **Pesquisa Estendida** (núcleo congelado + 3 extensões exploratórias pré-registradas).
- **Última atualização**: 2026-12-29

## Resumo Congelado
- **Data final comum**: `2026-12-28` (`2026*` parcial).
- **Aniversário anual do walk-forward**: **`07/04`** (`2015-04-07` início treino; `2018-04-07` início OOS; 9 janelas OOS).
- **Treino**: 3 anos, cada par começando em caixa, VT 40%, custo 0,15%, seleção por Sharpe líquido nas datas do `^SP500TR`.
- **Execução**: decisão em `t`, drift até `t+1`, custo sobre `|Δw|` em `t+1`, rendimento a partir de `t+2`.
- **Convenções**: `sinal(0)=0` mantém estado; `sigma_t` = std amostral (`ddof=1`) de 30 retornos simples × `sqrt(365)`; Kelly = janela `[t-364, t]`, `ddof=1`, `<90` dias → `0`.
