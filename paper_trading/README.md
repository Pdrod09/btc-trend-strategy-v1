# Paper Trading Exploratório — `WF_CruzamentoPuro_VT40_015`

> **AVISO IMPORTANTE**: Esta variante é classificada como **EXPLORATÓRIA**. O modelo principal (com confirmação de direção) **não** superou os 3 benchmarks no OOS. Embora `WF_CruzamentoPuro_VT40_015` tenha obtido Sharpe líquido `0,766` (vs. `0,636` BTC B&H, `0,661` S&P 500 TR e `0,532` BTC VT40 sem sinal), **nenhuma diferença contra os benchmarks atingiu significância estatística** (`IC 90%` cruzam zero; `DSR(N=81) = 0,641`).
>
> **É estritamente proibido enviar ordens reais, usar dinheiro real ou configurar chaves de API de negociação.**

## Arquivos
- `config.yaml` — parâmetros completos congelados no estado final do backtest (`2026-12-28`: par `20/30`, estado `caixa`, peso `0,0`, próxima reotimização anual em `2027-04-07`).
- `paper_trading.py` — baixa dados públicos (`BTC-USD`, `^SP500TR`, `DTB3`), **ignora o candle diário UTC ainda aberto**, faz *forward fill* do `DTB3`, reutiliza `src/`, simula ordens com custo `0,15%` em `t+1`, salva estado/histórico de forma idempotente e gera relatório com gráfico.
- `state.json`, `historico_diario.csv`, `historico_ordens.csv` — persistência em disco (incluindo `ultima_reotimizacao`).
- `outputs/acompanhamento.png` e `outputs/status_relatorio.md` — painel de acompanhamento.

## Execução manual

```powershell
# Online (dados públicos do Yahoo Finance e FRED)
.venv\Scripts\python.exe -m paper_trading.paper_trading

# Offline (usa data/raw/ para inspeção inicial sem rede)
.venv\Scripts\python.exe -m paper_trading.paper_trading --offline
```

## Agendamento diário recomendado (após o fechamento UTC 00:00)

### Windows (Agendador de Tarefas / PowerShell)
Execute diariamente às **21:30 BRT (00:30 UTC)** — 30 minutos após o fechamento do candle diário UTC:

```powershell
$action = New-ScheduledTaskAction `
  -Execute "C:\Users\pedro\Documents\Codagem - Programação\Trade Modeling\Medias_Bitcoin2026\.venv\Scripts\python.exe" `
  -Argument "-m paper_trading.paper_trading" `
  -WorkingDirectory "C:\Users\pedro\Documents\Codagem - Programação\Trade Modeling\Medias_Bitcoin2026"
$trigger = New-ScheduledTaskTrigger -Daily -At 21:30
Register-ScheduledTask -TaskName "BTC_PaperTrading_Exploratorio" -Action $action -Trigger $trigger
```

### Linux / macOS (`cron`)
```cron
30 0 * * * cd /caminho/para/btc-trend-strategy-v1 && .venv/bin/python -m paper_trading.paper_trading >> paper_trading/paper_trading.log 2>&1
```

## Comportamento de segurança
- **Rodar 2× no mesmo dia**: idempotente (nenhuma ordem duplicada).
- **Dias perdidos**: processa sequencialmente todos os candles UTC fechados pendentes.
- **Reotimização anual (`07/04`)**: salva `ultima_reotimizacao` em `state.json`; se o computador ficar desligado em `07/04`, reotimiza **uma única vez** no primeiro dia executado após a data e nunca mais no mesmo ano.
