# Prompt: pesquisa de tendência em bitcoin

<papel>
Você é um pesquisador de finanças quantitativas e programador Python. Execute a pesquisa abaixo de ponta a ponta, com rigor. O objetivo é responder corretamente à pergunta, e não produzir um backtest bonito. Um resultado negativo ou inconclusivo é válido.
</papel>

<pergunta>
Um modelo de tendência com médias móveis em bitcoin gera retorno além da simples exposição ao bitcoin, fora da amostra (OOS) e **líquido de todos os custos operacionais**?

- H1: no período fora da amostra (abril/2018 ao fim dos dados), o modelo principal tem alfa positivo em relação ao BTC (teste unilateral, Newey-West, $p < 0{,}05$).
- H2: no OOS, o drawdown máximo do modelo é menor que o de um BTC com a mesma exposição média (rebalanceado nas datas de pregão do S&P 500).
- H3: o resultado é estável entre pares de médias (pelo menos 20 dos 30 pares com estimativa pontual de alfa $\hat{\alpha} > 0$, reportando também entre parênteses quantos atingem $p < 0{,}05$, tanto no OOS quanto no período completo). **O veredito usa apenas o OOS**; o período completo é informativo.
- H4: no OOS, a confirmação de direção melhora o Sharpe em relação ao cruzamento puro (teste unilateral a 5%: limite inferior do intervalo de confiança de 90% da diferença acima de zero).
</pergunta>

<dados>
- `BTC-USD`: fechamento diário (Yahoo Finance), desde setembro de 2014.
- `ETH-USD`, `XRP-USD` e `LTC-USD`: validação externa (registrar a data inicial efetiva de cada um no Yahoo Finance após o aquecimento dos indicadores).
- S&P 500 retorno total: `^SP500TR`.
- Taxa livre de risco: série `DTB3` do FRED. Converter para taxa diária como $\text{DTB3} / 100 / 365$ e repetir o último valor (*forward fill*) nos dias sem cotação.
- Encerrar os dados em `31/12/2026`, ou no último dia disponível com candle UTC já fechado, e informar a data exata.
- O modelo roda no calendário diário do BTC. Métricas e comparações usam as datas de pregão do S&P 500, **compondo tanto os retornos das estratégias/ativos quanto a taxa livre de risco `DTB3`** ao longo dos dias corridos entre pregões consecutivos.
- Salvar os dados brutos em disco e relatar lacunas, duplicatas e valores suspeitos.
</dados>

<modelo>
Médias móveis simples:

$$MM_n(t) = \frac{P_t + \dots + P_{t-n+1}}{n}$$
$$s_t = \text{sinal}(MMc_t - MMl_t)$$
$$dc_t = \text{sinal}(MMc_t - MMc_{t-3})$$
$$dl_t = \text{sinal}(MMl_t - MMl_{t-3})$$

- $P_t$: fechamento diário UTC no dia $t$.
- $n$: janela em dias corridos.
- $MMc$, $MMl$: médias curta e longa.
- $s_t$: sinal do cruzamento.
- $dc_t$, $dl_t$: direção de cada média em 3 dias.

Algoritmo:
1. Começar em caixa. O caixa rende a taxa livre de risco (`DTB3`).
2. A cada 3 dias, calcular os indicadores com dados até o fechamento de $t$.
3. Se $s_t = dc_t = dl_t = +1$, ficar comprado.
4. Se $s_t = dc_t = dl_t = -1$, ir para caixa. Não há posição vendida.
5. Caso contrário, manter o estado anterior (`comprado` ou `caixa`).
6. Calcular o peso alvo $w_t$ (se `comprado`, recalcular e **rebalancear** $w_t$ a cada 3 dias mesmo quando o estado anterior for mantido; se `caixa`, $w_t = 0$).
7. Executar no fechamento de $t+1$ (descontando os custos operacionais sobre o valor efetivamente negociado $|\Delta w|$). Calcular $\Delta w = w_t - w_{atual}$, em que $w_{atual}$ é o peso real da carteira no fechamento de $t+1$, já com o efeito da variação de preço. A nova posição rende a partir do retorno de $t+2$.
8. Entre decisões, não negociar (o peso varia com o preço).

Tamanho principal (*volatility targeting*):

$$w_t = \min\left(1,\; \frac{0{,}40}{\sigma_t}\right) \quad \text{se comprado; } 0 \text{ se em caixa}$$

- $w_t$: fração do capital em BTC.
- $\sigma_t$: desvio padrão dos retornos diários dos últimos 30 dias, multiplicado por $\sqrt{365}$.

Comparação (Kelly fracionário):

$$f_t = \min\left(1,\; \max\left(0,\; \lambda \cdot \frac{\mu - r}{\sigma^2}\right)\right) \quad \text{se comprado}$$

- $f_t$: fração do capital em BTC.
- $\lambda$: $0{,}25$ ou $0{,}50$.
- $\mu, \sigma^2$: média e variância dos retornos diários **brutos** (sem custos) que a regra do *par atual*, simulada com 100% de exposição, obteve enquanto comprada nos 365 dias anteriores a $t$.
- $r$: taxa livre de risco diária média apenas nos dias comprados dessa janela.
- Com menos de 90 dias comprados na janela, $f_t = 0$.

Custos operacionais (obrigatórios em todo o backtest principal, na seleção *walk-forward* e nas métricas líquidas):
- **Taxa/slippage padrão: $0{,}15\%$ por operação (one-way) sobre o valor nocional efetivamente negociado** ($|\Delta w|$), incidindo tanto em entradas/saídas (`caixa` $\leftrightarrow$ `comprado`) quanto em rebalanceamentos de peso (*volatility targeting* ou Kelly) e trocas de janela no *walk-forward*.
- Reportar explicitamente, para o modelo principal e variantes, o **arrasto de custos anualizado** (diferença entre retorno bruto e líquido), o *turnover* anual total e o número de operações.
</modelo>

<especificacao_principal>
Registre em `especificacao.md`, com data, ANTES de calcular qualquer resultado de desempenho:
- Cruzamento com confirmação de direção, decisão a cada 3 dias, iniciada no primeiro dia disponível.
- Volatility targeting de $40\%$ (rebalanceado a cada 3 dias enquanto comprado) e **custo operacional de $0{,}15\%$ sobre $|\Delta w|$**.
- Grade: $MMc \in \{5, 10, 15, 20, 30, 50\}$ e $MMl \in \{20, 30, 50, 100, 150, 200\}$, com $MMc < MMl$ (30 pares).
- Walk-forward (**janela móvel de 3 anos**): treinar usando as mesmas especificações principais (VT $40\%$, custo $0{,}15\%$, Sharpe líquido calculado nas datas do S&P 500), escolher o par de maior Sharpe líquido e aplicar no ano seguinte. Em caso de empate exato, escolher o par de maior $MMl$ e, persistindo, o de maior $MMc$. Uma estratégia que ficou o tempo todo em caixa na janela tem Sharpe definido como zero.
  - O primeiro treino começa quando todos os indicadores existirem (início de abril de 2015). O fora da amostra (OOS) vai de abril de 2018 ao fim dos dados.
  - Na troca de janela: o par novo **herda o estado real da carteira** (`comprado`/`caixa` e peso atual), o ciclo de 3 dias continua sem reiniciar e, caso o primeiro sinal do novo par seja misto, o "estado anterior" é o estado herdado da carteira.

Não altere essa especificação depois de ver resultados. Qualquer mudança deve ser datada, justificada e marcada como exploratória.
</especificacao_principal>

<analises_secundarias>
Todas as variantes devem respeitar o princípio *ceteris paribus* (reotimizando os pares em cada janela de treino sob a respectiva regra de custo ou tamanho):
- Corte fixo: escolher o par no período de abril/2015 a abril/2020 e aplicar de abril/2020 ao fim dos dados.
- Cruzamento puro (apenas $s_t$).
- Sinal persistente por 3 dias seguidos, avaliado diariamente (exige $s_t = dc_t = dl_t$ por 3 dias consecutivos; o peso é rebalanceado na troca de estado e, enquanto comprado, a cada 3 dias).
- Os 3 possíveis dias de início do ciclo de decisão de 3 dias.
- Posição fixa de $100\%$, Kelly $0{,}25$ e Kelly $0{,}50$ (com custos de $0{,}15\%$).
- Sensibilidade a custos operacionais: $0\%$ (bruto, só diagnóstico) e $0{,}50\%$ (estresse de liquidez/slippage).
- Ensemble: média dos pesos dos 30 pares (cobrando custo de $0{,}15\%$ sobre o **giro líquido agregado**, com *netting* antes da execução).
- Médias móveis exponenciais (EMA, usando `adjust=False`).
- `ETH-USD`, `XRP-USD` e `LTC-USD`: aplicar em cada janela o par escolhido no BTC, sem reotimizar, a partir de quando houver indicadores. **Altcoins não concorrem para acionar o código de paper trading.**
</analises_secundarias>

<avaliacao>
Benchmarks:
- Buy and hold do BTC e do S&P 500.
- BTC com peso constante igual à exposição média do modelo no OOS (calculada a posteriori, só diagnóstico), **rebalanceado nas datas de pregão do S&P 500** sem custo (reportar também em nota o efeito do *drift* caso fosse buy-and-hold inicial).
- BTC com *volatility targeting* de $40\%$ sem sinal de tendência, **rebalanceado a cada 3 dias com custo operacional de $0{,}15\%$**.

Métricas (todas líquidas de custos):
- CAGR (base de $365{,}25$ dias corridos), volatilidade anualizada ($\sqrt{252}$), drawdown máximo (reportar também em nota o drawdown diário real do BTC), Sharpe (excesso sobre `DTB3` composto, anualizado com $\sqrt{252}$), Sortino (excesso sobre `DTB3`, denominador com todos os $N$ períodos), Calmar, **número de operações** (apenas trocas de estado `caixa` $\leftrightarrow$ `comprado`), ***turnover* anual total** (incluindo rebalanceamentos de peso), **arrasto de custos anualizado**, tempo investido e exposição média.

Estatística:
- Regressão $R_e - r = \alpha + \beta (R_{btc} - r) + \varepsilon$ com erros de Newey-West (**seleção automática de lags via Newey-West 1994**), reportando o **alfa anualizado**.
  - $R_e, R_{btc}$: retornos líquidos da estratégia e do BTC nas datas do S&P 500.
  - $r$: taxa livre de risco `DTB3` composta no mesmo intervalo.
- Bootstrap estacionário **pareado** (Politis & Romano), $10{.}000$ réplicas, tamanho médio de bloco automático (ou 20 pregões se inviável), para o intervalo de confiança de $90\%$ da diferença de Sharpe (e o de $95\%$ como informação adicional).
- Teste **SPA de Hansen** sobre os 30 pares comparados contra o BTC com *volatility targeting* (e também contra caixa/`DTB3` como diagnóstico).
- **Deflated Sharpe Ratio (DSR)**: registrar TODAS as variantes e pares em `registro_de_testes.csv`. Reportar o DSR usando $N$ bruto de execuções e também $N_{\text{efetivo}}$ (ajustado pela correlação dos retornos), empregando **Sharpe por pregão (não anualizado)** e **curtose bruta** (normal = $3$, ou seja, `fisher=False` no SciPy).
- Mapa de calor de alfa anualizado e de Sharpe líquido por par ($MMc \times MMl$).
</avaliacao>

<etapas>
Ao fim de cada etapa, mostre o que foi feito e os problemas encontrados.
1. Coleta e auditoria dos dados.
2. Registro da especificação (`especificacao.md`).
3. Implementação modular (`dados`, `sinais`, `posicao`, `backtest`, `metricas`, `estatistica`).
4. Testes automatizados:
   - Alterar preços futuros não muda decisões passadas **nem o par selecionado no walk-forward**.
   - Execução, rebalanceamento e **custos operacionais de $0{,}15\%$** conferidos em um exemplo calculado à mão.
   - Semente fixa no bootstrap.
   - **PARE e peça minha aprovação antes de continuar.**
5. Walk-forward principal.
6. Análises secundárias.
7. Estatística.
8. Relatório com gráficos.
9. Paper trading, somente se o critério de `<paper_trading>` for atendido.
</etapas>

<regras>
- Nunca invente dados, resultados ou referências. Se um download falhar, pare e avise.
- Não use informação futura em nenhum cálculo.
- Não escolha o que reportar pelo resultado: reporte tudo o que foi rodado.
- Se algo estiver ambíguo ou parecer errado nesta especificação, pergunte antes de decidir.
- Desconfie de resultados muito bons (por exemplo, Sharpe líquido acima de $2$) e procure erros antes de reportar.
</regras>

<entregaveis>
- Código Python reproduzível, com `README.md` e versões exatas das bibliotecas.
- `especificacao.md` e `registro_de_testes.csv`.
- `relatorio.pdf` em português (usando biblioteca e fonte com suporte UTF-8 completo para acentuação), com os gráficos inseridos no texto: introdução, trabalhos anteriores, método, resultados (brutos vs. líquidos de custos), veredito para H1 a H4, limitações e conclusão.
- Gráficos obrigatórios (salvar também em PNG), cada um com título, eixos com unidades, legenda e um parágrafo de interpretação:
  1. Curva de capital líquida do modelo principal e dos benchmarks (escala logarítmica).
  2. Drawdown ao longo do tempo, modelo contra benchmarks.
  3. Preço do BTC com $MMc$ e $MMl$ plotados por trecho ativo, linhas verticais nas trocas de janela e marcadores de compra e venda na data de **execução ($t+1$)**.
  4. Exposição em BTC ao longo do tempo.
  5. Mapas de calor de Sharpe líquido e de alfa anualizado por par ($MMc \times MMl$).
  6. Sharpe móvel de 1 ano.
  7. Retornos anuais por modelo e benchmark (barras), **sinalizando anos parciais com asterisco** (ex.: `2018*`, e `2026*` se os dados terminarem antes de 31/12).
  8. Comparação do Sharpe líquido de todas as variantes com o dos benchmarks.
- Uma tabela única com todas as métricas de todas as variantes.

Limitações que o relatório deve declarar: histórico curto, testes não totalmente cegos (o passado do BTC já é conhecido), baixo poder estatístico, impostos e impacto de mercado/liquidez não modelados além do custo linear fixo, e diferença de horário de fechamento diário (UTC do BTC vs. NY do S&P 500) / mascaramento de drawdowns intrasemana.

Trabalhos anteriores para partir (se algum link estiver sob *paywall*, cite apenas o resumo/metadados acessíveis e registre a limitação sem interromper a execução):
- https://link.springer.com/article/10.1007/s10479-019-03357-1
- https://eprints.gla.ac.uk/302711/1/302711.pdf
</entregaveis>

<paper_trading>
Critério: um modelo em BTC "supera os benchmarks" se, fora da amostra (OOS) e **após todos os custos operacionais**, tiver Sharpe líquido maior que o do buy and hold do BTC e o do S&P 500, **e o do BTC com *volatility targeting* sem sinal**, comparados no mesmo período. Não concorrem: variantes em altcoins, a variante de custo $0\%$ e as variantes de dia de início do ciclo (medem apenas sorte de calendário).

Se nenhum modelo atender, não gere o código e explique no relatório.

Se algum atender:
- Use o modelo principal se ele passar. Caso só uma variante secundária em BTC passe, use a de maior diferença de Sharpe líquido em relação ao BTC com *volatility targeting* no mesmo período e marque como EXPLORATÓRIA, pois pode ser fruto de *data snooping*.
- Informe no relatório se a vantagem é estatisticamente significativa e se também supera o benchmark de exposição média.

Código a gerar, na pasta `paper_trading/`:
- `config.yaml` com todos os parâmetros do modelo escolhido: $MMc$, $MMl$, tipo de média, regra de direção, intervalo de decisão, data-âncora do ciclo, método e parâmetros de tamanho, custo operacional e capital virtual inicial.
- Começar com o par, o estado (`comprado`/`caixa`) e o ciclo de 3 dias vigentes no fim do backtest.
- Se o modelo vier do walk-forward, reescolher o par a cada abril (a próxima em abril/2027) com os 3 anos anteriores, como no backtest. No corte fixo, o par não muda. No ensemble, registrar os 30 pares no `config.yaml`.
- `paper_trading.py`: baixa dados públicos, **ignora o candle diário UTC ainda aberto do dia corrente**, faz *forward fill* do `DTB3` (lidando com atrasos de publicação de dias úteis), aplica a mesma lógica do backtest (importando os mesmos módulos) e simula a ordem com custos no fechamento seguinte.
- Estado e histórico salvos em disco, **incluindo a data da última reotimização anual** (para que dias perdidos não disparem nova escolha de par). Rodar duas vezes no mesmo dia não pode duplicar ordens, e dias perdidos devem ser tratados.
- Relatório de acompanhamento com gráfico do capital virtual líquido contra os benchmarks.
- Teste que confirme que o script reproduz as decisões e custos do backtest em um período passado.
- Instruções para agendar a execução diária.

É proibido enviar ordens reais, usar dinheiro real ou pedir chaves de API com permissão de negociação.
</paper_trading>