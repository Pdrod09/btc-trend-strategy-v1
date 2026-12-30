# Project State — Medias_Bitcoin2026

## Posição Atual
- **Fase atual**: **Fase 1 concluída** → aguardando confirmação para iniciar **Fase 2 (`especificacao.md`)**.
- **Repositório**: `https://github.com/Pdrod09/btc-trend-strategy-v1` (público, `origin` configurado).
- **Nível de pesquisa**: **Pesquisa Estendida** (núcleo congelado + extensões exploratórias separadas).
- **Última atualização**: 2026-12-29

## Achados da Etapa 1 (Dados e Auditoria)
- **Data final efetiva comum (BTC + altcoins + DTB3)**: **`2026-12-28`** (`^SP500TR` chegou a `2026-12-29`, mas as séries cripto e `DTB3` terminam em `2026-12-28`). Logo, `2026` é ano parcial (`2026*`).
- **Primeira data com indicadores completos (`MM200` + lag de direção 3d)**:
  - `BTC-USD`: **`2015-04-07`** (início dos dados: `2014-09-17`, 4.486 dias)
  - `LTC-USD`: **`2015-04-07`** (início dos dados: `2014-09-17`, 4.486 dias)
  - `ETH-USD`: **`2018-05-30`** (início dos dados: `2017-11-09`, 3.337 dias)
  - `XRP-USD`: **`2018-05-30`** (início dos dados: `2017-11-09`, 3.337 dias)
- **Aniversário anual do walk-forward**: **`07/04`** de cada ano (`2018-04-07` início do OOS; trocas anuais até `2026-04-07`; próxima no paper trading em `2027-04-07`).
- **Integridade**: zero duplicatas, zero NaNs, zero preços não positivos, zero lacunas de calendário em cripto, zero erros OHLC.
- **`DTB3`**: 136 NaNs em feriados federais dos EUA (tratados por `ffill`), e **8 valores levemente negativos** (mínimo `-0,05% a.a.`), refletindo episódios reais de juros curtos negativos.

## Decisões Confirmadas pelo Usuário
1. `.venv` com `yfinance 1.9.0` instalado agora; `statsmodels` e PDF UTF-8 serão instalados nas etapas 7 e 8.
2. Troca anual do walk-forward no aniversário exato (`07/04`).
3. Janela de treino de 3 anos simulando cada par **começando em caixa**.
4. Convenções numéricas finas definidas e a congelar em `especificacao.md`.
5. Pausa a cada etapa com sugestão de profundidade do modelo Gemini para a próxima etapa.
