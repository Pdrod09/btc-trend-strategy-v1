# Especificação da Pesquisa — Modelo de Tendência em Bitcoin

- **Data de congelamento**: `2026-12-29`
- **Status**: **CONGELADA** (nenhum resultado de desempenho ou backtest foi calculado até esta data)
- **Commit dos dados brutos**: `48d6577` (`https://github.com/Pdrod09/btc-trend-strategy-v1`)
- **Fonte original**: [prompt_pesquisa_tendencia_bitcoin_final.md](prompt_pesquisa_tendencia_bitcoin_final.md)

> **Regra de integridade**: Não alterar os itens das Seções 1–9 após visualizar resultados de desempenho. Qualquer ajuste ou extensão posterior deve ser datado, justificado e marcado explicitamente como **EXPLORATÓRIO**.

---

## 1. Pergunta de Pesquisa e Hipóteses Formais (OOS)

**Pergunta**: Um modelo de tendência com médias móveis em Bitcoin gera retorno além da simples exposição ao Bitcoin, fora da amostra (OOS) e **líquido de todos os custos operacionais** (`0,15%` one-way)?

- **H1**: No período OOS (`2018-04-07` a `2026-12-28`), o modelo principal tem alfa positivo em relação ao BTC na regressão em excesso sobre `DTB3`, com erros-padrão de Newey-West (seleção automática de lags via Newey-West 1994), teste unilateral, `p < 0,05`.
- **H2**: No OOS, o drawdown máximo do modelo principal (nas datas de pregão do S&P 500) é menor que o de um BTC com a mesma exposição média do modelo no OOS (rebalanceado nas datas de pregão do S&P 500, sem custo).
- **H3**: Estabilidade entre pares — pelo menos 20 dos 30 pares (grade `MMc × MMl` fixa no período OOS) apresentam estimativa pontual de alfa $\hat{\alpha} > 0$. Reportar também, entre parênteses, quantos atingem `p < 0,05` unilateral, tanto no OOS quanto no período completo. **O veredito usa apenas o OOS**; o período completo é informativo.
- **H4**: No OOS, a confirmação de direção melhora o Sharpe líquido em relação ao cruzamento puro (teste unilateral a 5%: limite inferior do intervalo de confiança de 90% da diferença de Sharpe, via bootstrap estacionário pareado, acima de zero).

---

## 2. Dados, Hashes e Calendários

### 2.1 Séries brutas congeladas (`data/raw/`)

| Série | Arquivo | Início | Fim | Linhas | 1ª data indicadores (`MM200` + 3d) | SHA-256 |
|---|---|---|---|---:|---|---|
| `BTC-USD` | `data/raw/btc_usd.csv` | `2014-09-17` | `2026-12-28` | 4.486 | `2015-04-07` | `dc81d8a6cea1e65404bb49d02b0740a8d7f6785925e0db7175a6ec112433b9fd` |
| `ETH-USD` | `data/raw/eth_usd.csv` | `2017-11-09` | `2026-12-28` | 3.337 | `2018-05-30` | `bed6e5f1778df560c39c2abc7ee41e180f44662a3663d48124317663179f4a86` |
| `XRP-USD` | `data/raw/xrp_usd.csv` | `2017-11-09` | `2026-12-28` | 3.337 | `2018-05-30` | `6980b95f4aeb7fb91b797bf2e24d68a8f1502641d060fee2c7de7bc659e8120f` |
| `LTC-USD` | `data/raw/ltc_usd.csv` | `2014-09-17` | `2026-12-28` | 4.486 | `2015-04-07` | `52b2ffade425b7698dc726ff619d04c618c5d7ef6703122a77cfe2c1cda67e83` |
| `^SP500TR` | `data/raw/idx_sp500tr.csv` | `2014-09-02` | `2026-12-29` | 3.100 | — | `56d1f47062d28dc4911c365e4839ebe410e582c12e882c3541b415a168448bb3` |
| `DTB3` | `data/raw/dtb3.csv` | `2014-09-01` | `2026-12-28` | 3.216 | — | `33e100a9b952657617a3064b1266019d10910d958b6c03a9c3d2bcc135271d28` |

### 2.2 Convenções de data e taxa livre de risco

- **Data final efetiva comum**: `2026-12-28` (último candle diário UTC fechado disponível simultaneamente nas 4 criptos e em `DTB3`). Assim, `2026` é ano parcial (`2026*`) e `2018` é ano parcial no OOS (`2018*`).
- **Taxa livre de risco (`DTB3`)**: convertida para taxa diária por `DTB3 / 100 / 365`, com *forward fill* no calendário diário UTC (mantendo os 8 episódios reais levemente negativos em set–out/2015 e 25–26/03/2020, mín. `-0,05% a.a.`).
- **Calendário de decisão e execução**: diário UTC do ativo cripto (`BTC-USD` no modelo principal).
- **Calendário de métricas e inferência**: datas de pregão do `^SP500TR` (filtradas `<= 2026-12-28`), compondo retornos diários da estratégia/ativos e `DTB3` ao longo de todos os dias corridos no intervalo `(d_{i-1}, d_i]`.

---

## 3. Modelo Principal (Sinais, Execução e Custos)

### 3.1 Indicadores e sinais

Médias móveis simples (SMA) sobre fechamento diário UTC `P_t`:

- `MM_n(t) = média(P_{t-n+1}, ..., P_t)`
- `s_t = sinal(MMc_t - MMl_t)`
- `dc_t = sinal(MMc_t - MMc_{t-3})`
- `dl_t = sinal(MMl_t - MMl_{t-3})`

**Convenção para empate exato**: `sinal(0) = 0`. Quando qualquer um dos três sinais é `0` (ou há sinais mistos), cai no caso "manter o estado anterior".

### 3.2 Algoritmo de decisão, drift e execução

1. Começar em caixa (`estado = caixa`, `w = 0`). O caixa rende `DTB3` diário.
2. A cada 3 dias corridos a partir de `2015-04-07` (`(t - t_0).days % 3 == 0`), calcular indicadores com dados até o fechamento de `t`:
   - Se `s_t = dc_t = dl_t = +1`: `estado = comprado`.
   - Se `s_t = dc_t = dl_t = -1`: `estado = caixa`.
   - Caso contrário: manter `estado` anterior.
3. Calcular peso alvo `w_t`:
   - Se `estado = comprado`: recalcular e **rebalancear** `w_t` a cada 3 dias, mesmo quando o estado anterior for mantido.
   - Se `estado = caixa`: `w_t = 0`.
4. **Execução no fechamento de `t+1`**:
   - Durante o dia `t+1`, o portfólio rende conforme o peso herdado de `t` (`w_prev`):
     `ret_bruto_{t+1} = w_prev * r_ativo_{t+1} + (1 - w_prev) * r_rf_{t+1}`
   - Peso real no fechamento de `t+1`, já após o efeito da variação de preços (drift):
     `w_atual = [w_prev * (1 + r_ativo_{t+1})] / (1 + ret_bruto_{t+1})`
   - Negociação executada: `Δw = w_t - w_atual`.
   - Custo operacional descontado no fechamento de `t+1`: `custo_{t+1} = c * |Δw|`.
   - Retorno líquido em `t+1`: `ret_liq_{t+1} = (1 + ret_bruto_{t+1}) * (1 - c * |Δw|) - 1`.
   - A nova posição `w_t` passa a render a partir do retorno de **`t+2`**.
5. Entre datas de decisão, não há negociação: `w` varia naturalmente com os preços (drift).

> Nota: em `ret_liq_{t+1} = (1 + ret_bruto_{t+1}) * (1 - c * |Δw|) - 1`, o custo incide exatamente sobre o valor nocional efetivamente negociado (`|Δw| * patrimônio_antes_custo`).

### 3.3 Dimensionamento de posição

- **Principal — Volatility Targeting (`40%`)**:
  `w_t = min(1, 0,40 / sigma_t)` se `comprado`; `0` se `caixa`.
  - `sigma_t`: desvio padrão amostral (`ddof=1`) dos últimos 30 retornos simples diários (`pct_change()`), encerrando em `t`, multiplicado por `sqrt(365)`.
  - Se `sigma_t == 0` ou `NaN`: `w_t = 0` (postura conservadora, evitando divisão por zero).
- **Comparação — Kelly fracionário (`λ = 0,25` e `0,50`)**:
  `f_t = min(1, max(0, λ * (mu - r) / sigma^2))` se `comprado`; `0` se `caixa`.
  - Janela móvel de 365 dias corridos encerrando em `t` (`[t-364, t]`).
  - `mu` e `sigma^2` (variância amostral, `ddof=1`): retornos simples diários **brutos** (sem custos) que a regra do *par atual* (simulada com 100% de exposição) obteve nos dias em que esteve comprada na janela.
  - `r`: média de `DTB3` diário **apenas nos dias comprados** dessa janela.
  - Se `< 90` dias comprados na janela, ou `sigma^2 <= 0`, ou `NaN`: `f_t = 0`.

### 3.4 Custos operacionais e definições de giro

- **Custo padrão obrigatório**: `c = 0,0015` (`0,15%` one-way) sobre `|Δw|`, aplicado no backtest principal, na seleção walk-forward, nas variantes líquidas e no benchmark BTC VT 40%.
- **Número de operações**: contagem exclusiva de trocas de estado (`caixa ↔ comprado`) efetivamente executadas.
- **Turnover anual total**: `(soma de |Δw| incluindo rebalanceamentos de peso) / anos_corridos`.
- **Arrasto de custos anualizado**: `CAGR_bruto - CAGR_liquido` (reportando também o custo total anualizado em % a.a. para clareza).

---

## 4. Grade de Pares e Walk-Forward Principal

- **Grade (30 pares)**: `MMc ∈ {5, 10, 15, 20, 30, 50}`, `MMl ∈ {20, 30, 50, 100, 150, 200}`, com `MMc < MMl`.
- **Janela móvel de treino**: 3 anos corridos.
- **Data de troca anual**: **aniversário exato `07/04`** (confirmado pela primeira data com todos os indicadores completos do `BTC-USD`: `2015-04-07`).
- **Simulação em cada janela de treino**: cada um dos 30 pares é simulado **começando em caixa** (`w = 0`) no primeiro dia da janela de 3 anos, com VT `40%`, decisão a cada 3 dias e custo `0,15%` one-way.
- **Critério de escolha**: maior **Sharpe líquido** calculado nas datas de pregão do `^SP500TR` dentro da janela de treino (com `DTB3` composto). Estratégia 100% em caixa na janela tem Sharpe definido como `0`.
- **Desempate exato**: maior `MMl`; persistindo o empate, maior `MMc`.
- **Continuidade na troca de janela (OOS)**:
  - O novo par **herda o estado real da carteira** (`comprado`/`caixa` e peso atual pós-drift).
  - O ciclo de 3 dias **não reinicia** (mantém a âncora `2015-04-07`).
  - Se o primeiro sinal do novo par for misto ou `0`, o "estado anterior" é o estado herdado.
  - Se o novo par mudar o estado ou o peso alvo, o custo de `0,15%` sobre `|Δw|` incide normalmente na execução em `t+1`.

### 4.1 Cronograma exato das janelas walk-forward

| Janela | Treino (3 anos, início em caixa) | Aplicação OOS |
|---|---|---|
| 1 | `2015-04-07` a `2018-04-06` | `2018-04-07` a `2019-04-06` |
| 2 | `2016-04-07` a `2019-04-06` | `2019-04-07` a `2020-04-06` |
| 3 | `2017-04-07` a `2020-04-06` | `2020-04-07` a `2021-04-06` |
| 4 | `2018-04-07` a `2021-04-06` | `2021-04-07` a `2022-04-06` |
| 5 | `2019-04-07` a `2022-04-06` | `2022-04-07` a `2023-04-06` |
| 6 | `2020-04-07` a `2023-04-06` | `2023-04-07` a `2024-04-06` |
| 7 | `2021-04-07` a `2024-04-06` | `2024-04-07` a `2025-04-06` |
| 8 | `2022-04-07` a `2025-04-06` | `2025-04-07` a `2026-04-06` |
| 9 | `2023-04-07` a `2026-04-06` | `2026-04-07` a `2026-12-28` (`2026*`) |

*(Próxima reotimização anual em eventual paper trading: `2027-04-07`.)*

---

## 5. Análises Secundárias (*ceteris paribus*)

Todas reotimizam os pares em cada janela de treino sob a respectiva regra de custo ou tamanho (exceto altcoins e ensemble):

1. **Corte fixo**: escolher o par em `2015-04-07` a `2020-04-06` e aplicar em `2020-04-07` a `2026-12-28` (mesma convenção de aniversário `07/04`).
2. **Cruzamento puro**: apenas `s_t = +1` (comprado) / `s_t = -1` (caixa), sem `dc_t` e `dl_t`.
3. **Sinal persistente por 3 dias seguidos**: avaliado diariamente; exige `s_t = dc_t = dl_t = +1` por 3 dias consecutivos para entrar e `-1` por 3 dias consecutivos para sair; o peso é rebalanceado na troca de estado e, enquanto comprado, a cada 3 dias.
4. **Fases do ciclo de decisão de 3 dias**: os 3 possíveis dias de início (`offset = 0, 1, 2` a partir de `2015-04-07`).
5. **Dimensionamento alternativo** (com custo `0,15%`): posição fixa `100%`, Kelly `0,25` e Kelly `0,50`.
6. **Sensibilidade a custos operacionais**: `0%` (bruto, apenas diagnóstico) e `0,50%` (estresse de liquidez/slippage).
7. **Ensemble dos 30 pares**: média aritmética dos pesos alvo diários dos 30 pares, aplicando *netting* agregado antes da execução e cobrando `0,15%` sobre o giro líquido agregado `|Δw_ens|`.
8. **EMA (`adjust=False`)**: mesma regra principal substituindo SMA por `ewm(span=n, adjust=False).mean()`.
9. **Validação externa em altcoins (`ETH-USD`, `XRP-USD`, `LTC-USD`)**: aplicar em cada janela o par escolhido no BTC, **sem reotimizar**, a partir de quando houver indicadores completos (`LTC`: `2015-04-07`; `ETH` e `XRP`: `2018-05-30`). Não concorrem ao paper trading.

---

## 6. Benchmarks e Métricas

### 6.1 Benchmarks
1. Buy-and-hold de `BTC-USD`.
2. Buy-and-hold de `^SP500TR`.
3. `BTC-USD` com peso constante igual à exposição média do modelo principal no OOS (calculada *a posteriori*, apenas diagnóstico), **rebalanceado nas datas de pregão do S&P 500 sem custo** (reportar também em nota o efeito do drift caso fosse buy-and-hold inicial).
4. `BTC-USD` com *volatility targeting* de `40%` sem sinal de tendência, **rebalanceado a cada 3 dias com custo operacional de `0,15%`**.

### 6.2 Métricas (todas líquidas de custos)
- **CAGR**: base `365,25` dias corridos.
- **Volatilidade anualizada**: desvio padrão dos retornos nas datas S&P 500 × `sqrt(252)`.
- **Drawdown máximo**: nas datas S&P 500 (reportar também em nota o drawdown diário real do BTC).
- **Sharpe**: média do excesso `(R - r_rf_comp)` / desvio padrão amostral (`ddof=1`) × `sqrt(252)`.
- **Sortino**: média do excesso / `sqrt(mean(min(0, excesso)^2))` (denominador com **todos** os `N` períodos) × `sqrt(252)`.
- **Calmar**: `CAGR / |MaxDrawdown|`.
- **Operações**, **turnover anual total**, **arrasto de custos anualizado**, **tempo investido** e **exposição média**.

---

## 7. Inferência Estatística e Registro Anti-P-Hacking

- **Regressão de alfa (H1 e H3)**: `R_e - r = α + β (R_btc - r) + ε`, nas datas S&P 500, com erros de Newey-West e **seleção automática de lags (Newey-West 1994)**. Alfa anualizado reportado como `α * 252`.
- **Bootstrap estacionário pareado (H4)**: Politis & Romano, `B = 10.000` réplicas, semente fixa `seed = 42`, tamanho médio de bloco automático (fallback `20` pregões se inviável). Reportar IC `90%` (teste unilateral 5%) e IC `95%` adicional da diferença de Sharpe.
- **Teste SPA de Hansen**: sobre os 30 pares comparados contra `BTC VT 40%` (e também contra caixa/`DTB3` como diagnóstico), mesmo esquema de bootstrap estacionário.
- **Deflated Sharpe Ratio (DSR)**: registrar **todas** as variantes e pares em `registro_de_testes.csv`. Reportar DSR usando `N` bruto de execuções e `N_efetivo` (ajustado pela correlação dos retornos), usando **Sharpe por pregão (não anualizado)** e **curtose bruta (`fisher=False`)**.
- **Mapas de calor**: alfa anualizado e Sharpe líquido por par (`MMc × MMl`).

---

## 8. Critério de Paper Trading (Etapa 9)

Um modelo em BTC "supera os benchmarks" se, no OOS e **líquido de custos**, tiver Sharpe líquido simultaneamente maior que:
- `BTC-USD` Buy-and-Hold,
- `^SP500TR` Buy-and-Hold, e
- `BTC-USD` com *volatility targeting* de `40%` sem sinal (rebalanceado a cada 3 dias, custo `0,15%`).

Não concorrem: altcoins, variante de custo `0%` e fases do ciclo (`offset = 1, 2`). Se nenhum modelo atender, não gerar código de paper trading e justificar no relatório.

---

## 9. Extensões — Nível Pesquisa Estendida (MARCADAS COMO EXPLORATÓRIAS)

Definidas antecipadamente antes de ver resultados, mas **estritamente separadas** do veredito formal (H1–H4) e do critério de paper trading:

1. **Estabilidade por regimes / subperíodos**: desempenho do modelo principal vs. benchmarks em ciclos de alta (*bull*) e baixa (*bear*) do BTC (ex.: 2018 bear, 2019–2021 bull, 2022 bear, 2023–2026).
2. **Sensibilidade ao alvo de volatilidade**: `target_vol ∈ {20%, 30%, 40%, 50%, 60%}` (reotimizado *ceteris paribus*, custo `0,15%`).
3. **Sensibilidade ao lag de execução**: `t+1` (padrão) vs. `t+2` (atraso operacional de 1 dia extra).
