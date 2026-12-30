# Project State — Medias_Bitcoin2026

## Posição Atual
- **Fase atual**: **Fase 3 concluída** → aguardando confirmação para iniciar **Fase 4 (Testes automatizados — STOP obrigatório após passar)**.
- **Repositório**: `https://github.com/Pdrod09/btc-trend-strategy-v1` (público, `origin` configurado).
- **Especificação**: `especificacao.md` congelada em `2026-12-29` (commit `2f96db8`).
- **Resultados de desempenho**: **nenhum executado ainda**.
- **Nível de pesquisa**: **Pesquisa Estendida** (núcleo congelado + 3 extensões exploratórias pré-registradas).
- **Última atualização**: 2026-12-29

## Módulos Implementados (`src/`)
- `dados.py`: coleta, auditoria SHA-256, `DTB3` diário, composição S&P 500.
- `sinais.py`: SMA/EMA (`adjust=False`), cruzamento + direção, persistência 3d, máquina de estado, grade 30 pares.
- `posicao.py`: VT 40% (`30d`, `ddof=1`, `√365`), fixo 100%, Kelly fracionário.
- `backtest.py`: motor causal único (execução `t+1`, drift exato, custo `|Δw|`), walk-forward com herança, corte fixo, ensemble com netting, altcoins.
- `metricas.py`: CAGR (`365,25`), vol (`√252`), drawdown (S&P 500 e diário), Sharpe, Sortino (todos N), Calmar, giro e arrasto.
- `estatistica.py`: Newey-West (1994), bootstrap estacionário pareado (Politis & Romano), SPA de Hansen (2005), DSR (`N` bruto e `N_efetivo`).
