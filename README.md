# Pesquisa de Tendência em Bitcoin (`btc-trend-strategy-v1`)

Pesquisa quantitativa reproduzível para testar se um modelo de tendência com médias móveis em Bitcoin gera retorno além da simples exposição ao Bitcoin, fora da amostra (OOS) e **líquido de custos operacionais (`0,15%` one-way)**.

- **Especificação congelada**: [especificacao.md](especificacao.md) (registrada em `2026-12-29`, antes de qualquer resultado de desempenho).
- **Planejamento GSD**: `.planning/`.
- **Dados brutos auditados**: `data/raw/` (com hashes SHA-256 em `data/raw/audit_manifest.json`).

## Estrutura modular (`src/`)

Seguindo princípios de *codebase-design* (módulos profundos e fronteiras puras) e *ponytail* (mínimo código e dependências):

- `src/dados.py` — coleta (Yahoo Finance via `yfinance` e `DTB3` via CSV público FRED), auditoria SHA-256, `DTB3` diário com `ffill` e composição de retornos entre datas de pregão do S&P 500.
- `src/sinais.py` — SMA/EMA (`adjust=False`), sinais de cruzamento/direção, persistência de 3 dias, máquina de estado e grade dos 30 pares.
- `src/posicao.py` — Volatility Targeting (`40%`, `30d`, `ddof=1`, `√365`), posição fixa `100%` e Kelly fracionário (`λ = 0,25 / 0,50`).
- `src/backtest.py` — motor único de execução (`t`, *drift* em `t+1`, custo `|Δw|` em `t+1`, rendimento em `t+2`), *walk-forward* com herança de estado/peso, corte fixo, *ensemble* com *netting* e validação em altcoins.
- `src/metricas.py` — CAGR (`365,25`), volatilidade (`√252`), drawdown (S&P 500 e diário), Sharpe, Sortino (todos os `N` períodos), Calmar, operações, *turnover* anual e arrasto de custos.
- `src/estatistica.py` — regressão de alfa com Newey-West (1994), bootstrap estacionário pareado (Politis & Romano), teste SPA de Hansen (2005) e Deflated Sharpe Ratio (DSR com `N` bruto e `N_efetivo`).

## Como reproduzir o ambiente

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Coleta de dados e testes

```powershell
.venv\Scripts\python.exe -m src.dados
.venv\Scripts\pytest -v --cov=src
```
