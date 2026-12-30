# Pesquisa de Tendência em Bitcoin (`btc-trend-strategy-v1`)

Pesquisa quantitativa reproduzível para testar se um modelo de tendência com médias móveis em Bitcoin gera retorno além da simples exposição ao Bitcoin, fora da amostra (OOS: `2018-04-07` a `2026-12-28`) e **líquido de custos operacionais (`0,15%` one-way)**.

- **Especificação congelada**: [especificacao.md](especificacao.md) (`2026-12-29`, commit `2f96db8`, antes de qualquer resultado).
- **Relatório final**: [relatorio.pdf](relatorio.pdf) (português UTF-8, 8 gráficos em `outputs/figuras/`).
- **Registro anti-p-hacking**: [registro_de_testes.csv](registro_de_testes.csv) (81 execuções).
- **Dados brutos auditados**: `data/raw/` (hashes SHA-256 em `data/raw/audit_manifest.json`).
- **Paper trading (EXPLORATÓRIO)**: [paper_trading/README.md](paper_trading/README.md) (`WF_CruzamentoPuro_VT40_015`, sem dinheiro real nem chaves de API).
- **Planejamento GSD**: `.planning/`.

## Estrutura modular (`src/`)

- `src/dados.py` — coleta (Yahoo Finance via `yfinance` e `DTB3` via CSV público FRED), auditoria SHA-256, `DTB3` diário com `ffill` e composição no calendário S&P 500.
- `src/sinais.py` — SMA/EMA (`adjust=False`), sinais de cruzamento/direção, persistência de 3 dias, máquina de estado e grade dos 30 pares.
- `src/posicao.py` — Volatility Targeting (`40%`, `30d`, `ddof=1`, `√365`), posição fixa `100%` e Kelly fracionário (`λ = 0,25 / 0,50`).
- `src/backtest.py` — motor único de execução (`t`, *drift* em `t+1`, custo `|Δw|` em `t+1`, rendimento em `t+2`), *walk-forward* com herança de estado/peso, corte fixo, *ensemble* com *netting* e validação em altcoins.
- `src/metricas.py` — CAGR (`365,25`), volatilidade (`√252`), drawdown (S&P 500 e diário), Sharpe, Sortino (todos os `N` períodos), Calmar, operações, *turnover* anual e arrasto de custos.
- `src/estatistica.py` — Newey-West (1994) validado contra `statsmodels`, bootstrap estacionário pareado (Politis & Romano), teste SPA de Hansen (2005) e Deflated Sharpe Ratio (DSR com `N` bruto e `N_efetivo`).

## Como reproduzir

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\pytest -v --cov=src --cov=paper_trading
.venv\Scripts\python.exe -m scripts.run_etapa5
.venv\Scripts\python.exe -m scripts.run_etapa6
.venv\Scripts\python.exe -m scripts.run_etapa7
.venv\Scripts\python.exe -m scripts.run_etapa8
.venv\Scripts\python.exe -m paper_trading.paper_trading
```
