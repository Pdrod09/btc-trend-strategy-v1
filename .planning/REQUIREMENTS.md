# Requisitos — Pesquisa de Tendência em Bitcoin

## R1 — Dados e Auditoria (Etapa 1)
- [ ] Baixar e salvar em disco dados brutos de `BTC-USD` (desde set/2014), `ETH-USD`, `XRP-USD`, `LTC-USD`, `^SP500TR` (Yahoo Finance) e `DTB3` (FRED).
- [ ] Encerrar em `31/12/2026` ou último candle diário UTC fechado disponível; informar data exata.
- [ ] Converter `DTB3` para taxa diária `DTB3 / 100 / 365` com *forward fill* nos dias sem cotação.
- [ ] Auditar e relatar lacunas, duplicatas, datas iniciais efetivas (pós-aquecimento para altcoins) e valores suspeitos.

## R2 — Especificação Congelada (Etapa 2)
- [ ] Registrar `especificacao.md` com data **antes** de calcular qualquer resultado de desempenho.
- [ ] Cobrir regra de sinal, execução `t+1` (rendimento em `t+2`), VT 40%, Kelly, custos 0,15%, grade de 30 pares, walk-forward de 3 anos, desempate e herança de estado na troca de janela.
- [ ] Marcar explicitamente qualquer decisão para ambiguidades resolvidas com o usuário.

## R3 — Arquitetura Modular (Etapa 3)
- [ ] Implementar 6 módulos profundos e enxutos: `dados`, `sinais`, `posicao`, `backtest`, `metricas`, `estatistica`.
- [ ] `README.md` e registro de versões exatas das bibliotecas (`requirements.txt`).
- [ ] Grade de 30 pares: `MMc ∈ {5,10,15,20,30,50}`, `MMl ∈ {20,30,50,100,150,200}`, `MMc < MMl`.
- [ ] Alinhamento por datas de pregão do S&P 500 compondo retornos e `DTB3` entre pregões.

## R4 — Testes Automatizados (Etapa 4 — GATE OBRIGATÓRIO)
- [ ] Teste de causalidade (*no look-ahead*): alterar preços futuros não altera decisões passadas **nem** o par escolhido no walk-forward.
- [ ] Teste manual exato: execução em `t+1`, drift de peso `w_atual`, rebalanceamento e custos de 0,15% conferidos à mão.
- [ ] Teste de determinismo: semente fixa no bootstrap estacionário.
- [ ] Cobertura >= 80% nos módulos core.
- [ ] **Parar e aguardar aprovação explícita do usuário antes da Etapa 5.**

## R5 — Walk-Forward Principal (Etapa 5)
- [ ] Executar walk-forward 3 anos (treino desde abril/2015, OOS de abril/2018 ao fim dos dados) com VT 40% e custo 0,15%.
- [ ] Herdar estado real (`comprado`/`caixa` e peso atual) e manter ciclo de 3 dias contínuo nas trocas de janela.
- [ ] Calcular métricas completas (líquidas e brutas) vs. benchmarks: BTC B&H, S&P 500 TR, BTC exposição média constante (rebalanceado em pregões S&P 500 sem custo + nota sobre drift) e BTC VT 40% sem sinal (rebal 3d, custo 0,15%).

## R6 — Análises Secundárias (Etapa 6)
- [ ] Todas seguindo *ceteris paribus* (reotimizando sob a respectiva regra):
  - Corte fixo (treino abr/2015–abr/2020, OOS abr/2020–fim)
  - Cruzamento puro (apenas `s_t`)
  - Sinal persistente por 3 dias seguidos (avaliado diariamente)
  - 3 dias de início possíveis do ciclo de 3 dias
  - Posição fixa 100%, Kelly 0,25 e Kelly 0,50 (custo 0,15%)
  - Sensibilidade a custos: 0% (bruto diagnóstico) e 0,50% (estresse)
  - Ensemble (média dos pesos dos 30 pares, netting antes de cobrar 0,15%)
  - EMA (`adjust=False`)
  - Altcoins (`ETH-USD`, `XRP-USD`, `LTC-USD`) aplicando o par escolhido no BTC em cada janela sem reotimizar
- [ ] Registrar todas as execuções e pares em `registro_de_testes.csv`.

## R7 — Estatística (Etapa 7)
- [ ] Regressão `R_e - r = α + β(R_btc - r) + ε` com erros Newey-West (lags automáticos 1994), alfa anualizado, teste unilateral p < 0,05.
- [ ] Bootstrap estacionário pareado (Politis & Romano), 10.000 réplicas, bloco automático (fallback 20 pregões), IC 90% (e 95% adicional) da diferença de Sharpe.
- [ ] Teste SPA de Hansen sobre os 30 pares vs. BTC VT 40% (e vs. caixa/`DTB3` como diagnóstico).
- [ ] Deflated Sharpe Ratio (DSR) com `N` bruto e `N_efetivo`, Sharpe por pregão (não anualizado) e curtose bruta (`fisher=False`).
- [ ] Matrizes para mapas de calor de alfa anualizado e Sharpe líquido (`MMc × MMl`).

## R8 — Relatório e Gráficos (Etapa 8)
- [ ] Gerar os 8 gráficos obrigatórios em PNG (título, eixos com unidades, legenda e interpretação):
  1. Curva de capital líquida (escala logarítmica)
  2. Drawdown ao longo do tempo
  3. Preço do BTC com `MMc`/`MMl` ativos, linhas de troca de janela e marcadores em `t+1`
  4. Exposição em BTC ao longo do tempo
  5. Mapas de calor de Sharpe líquido e alfa anualizado
  6. Sharpe móvel de 1 ano
  7. Retornos anuais (barras) sinalizando anos parciais (`2018*`, `2026*`)
  8. Comparação de Sharpe líquido de todas as variantes vs. benchmarks
- [ ] Tabela única com todas as métricas de todas as variantes.
- [ ] `relatorio.pdf` em português com UTF-8 completo, gráficos inseridos, revisão de referências (registrando limitações de paywall), veredito H1–H4, limitações e conclusão.

## R9 — Paper Trading Condicional (Etapa 9)
- [ ] Avaliar critério `<paper_trading>` (excluir altcoins, custo 0% e fases do ciclo).
- [ ] Se nenhum atender: não gerar código e justificar no relatório.
- [ ] Se atender: gerar `paper_trading/` (`config.yaml`, `paper_trading.py`, testes de reprodução do backtest, relatório com gráfico e instruções de agendamento diário).
