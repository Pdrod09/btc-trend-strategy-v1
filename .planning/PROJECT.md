# Projeto: Pesquisa de Tendência em Bitcoin (Médias Móveis)

> Documento de contexto GSD derivado de `prompt_pesquisa_tendencia_bitcoin_final.md` (criado em 2026-12-29).

## Pergunta Central

Um modelo de tendência com médias móveis em Bitcoin gera retorno além da simples exposição ao Bitcoin, fora da amostra (OOS, abril/2018 ao fim dos dados) e **líquido de todos os custos operacionais** (0,15% one-way)?

Um resultado negativo ou inconclusivo é válido. O objetivo é rigor estatístico e reprodutibilidade, não um backtest atraente.

## Hipóteses Formais (OOS)

- **H1**: Alfa positivo em relação ao BTC no OOS (regressão em excesso sobre `DTB3`, erros Newey-West com lags automáticos de 1994, teste unilateral, p < 0,05).
- **H2**: Drawdown máximo no OOS menor que o de um BTC com a mesma exposição média (rebalanceado nas datas de pregão do S&P 500).
- **H3**: Estabilidade entre pares — pelo menos 20 dos 30 pares com estimativa pontual de alfa > 0 no OOS (reportar também quantos têm p < 0,05 no OOS e no período completo; veredito usa apenas OOS).
- **H4**: Confirmação de direção melhora o Sharpe frente ao cruzamento puro no OOS (teste unilateral a 5%: limite inferior do IC 90% por bootstrap estacionário pareado > 0).

## Restrições Não Negociáveis

- Zero *look-ahead bias* em indicadores, execução (`t+1`, rendimento a partir de `t+2`), *volatility targeting*, Kelly e seleção *walk-forward*.
- Custos operacionais obrigatórios (0,15% one-way sobre `|Δw|`) no backtest principal, na seleção *walk-forward* e nas métricas líquidas.
- Não inventar dados, resultados ou referências; se um download falhar, parar e avisar.
- Não escolher o que reportar pelo resultado: registrar todas as execuções em `registro_de_testes.csv`.
- Especificação congelada em `especificacao.md` com data **antes** de calcular qualquer resultado de desempenho.
- Paper trading **somente** se o critério em `<paper_trading>` for atendido; proibido enviar ordens reais ou pedir chaves de API de negociação.

## Filosofia de Código (Princípios)

Como as skills `codebase-design` e `ponytail` não estão instaladas localmente neste ambiente, aplicaremos explicitamente seus princípios:

- **`codebase-design` (módulos profundos)**:
  - Os 6 módulos do domínio (`dados`, `sinais`, `posicao`, `backtest`, `metricas`, `estatistica`) terão interfaces pequenas e coesas escondendo a complexidade interna.
  - Fronteiras limpas e testáveis (funções puras, tipos/DataFrames explícitos, sem estado global oculto).
  - Reutilização direta pelo `paper_trading/` (se ativado) sem duplicar lógica.
- **`ponytail` (mínimo necessário, YAGNI)**:
  - Preferir biblioteca padrão + `numpy`/`pandas`/`scipy`/`matplotlib` já instalados antes de adicionar dependências pesadas.
  - Sem camadas de abstração especulativas, factories ou frameworks desnecessários.
  - Código direto, legível, sem duplicação e com menor superfície possível para bugs.

## Ambiente Detectado

- OS: Windows
- Python: `3.12.9`
- Já instalados: `numpy 2.3.5`, `pandas 3.0.6`, `scipy 1.18.0`, `matplotlib 3.11.1`, `pytest 9.1.1`, `pytest-cov 7.1.0`, `pytest-mock 3.17.0`, `PyYAML 6.0.3`, `requests 2.34.2`.
- Data local atual: `2026-12-29 22:33 -03:00` (`2026-12-30T01:33Z`).

## Referências de Partida

- https://link.springer.com/article/10.1007/s10479-019-03357-1
- https://eprints.gla.ac.uk/302711/1/302711.pdf
