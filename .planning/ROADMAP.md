# Roadmap — Medias_Bitcoin2026 (GSD)

> Repositório público: `https://github.com/Pdrod09/btc-trend-strategy-v1`
> Nível de profundidade da pesquisa: **Pesquisa Estendida** (núcleo congelado + exploratórios separados).
> Política de execução: **pausar ao fim de cada etapa com sugestões de profundidade do modelo Gemini para a próxima etapa**.

| Fase | Etapa do Prompt | Objetivo | Entregáveis Principais | Gate | Status |
|------|-----------------|----------|------------------------|------|--------|
| 0 | Setup GSD | Estruturar `.planning/` e alinhar ambiguidades | `.planning/{PROJECT,config,REQUIREMENTS,ROADMAP,STATE}.md` | Alinhado | **CONCLUÍDA** |
| 1 | Etapa 1 | Repo GitHub, `.venv`, coleta e auditoria de dados | `data/raw/*`, `src/dados.py`, `audit_manifest.json` | Pausa + profundidade | **CONCLUÍDA** |
| 2 | Etapa 2 | Registro da especificação congelada | `especificacao.md` (datada, antes de resultados) | Pausa + profundidade | **CONCLUÍDA** |
| 3 | Etapa 3 | Implementação modular (`codebase-design` + `ponytail`) | `src/{dados,sinais,posicao,backtest,metricas,estatistica}.py`, `requirements.txt`, `README.md` | Pausa + profundidade | **CONCLUÍDA** |
| 4 | Etapa 4 | Testes automatizados de causalidade, custos e bootstrap | `tests/test_*.py` (32/32, 91% cobertura) | STOP aprovado | **CONCLUÍDA** |
| 5 | Etapa 5 | Walk-forward principal e benchmarks | `scripts/run_etapa5.py`, `outputs/etapa5/*` | Pausa + profundidade | **CONCLUÍDA** |
| 6 | Etapa 6 | Análises secundárias *ceteris paribus* + altcoins + exploratórios | `scripts/run_etapa6.py`, `outputs/etapa6/*`, `registro_de_testes.csv` (81 execuções) | Pausa + profundidade | **CONCLUÍDA** |
| 7 | Etapa 7 | Inferência estatística (NW, Bootstrap, SPA, DSR) | `scripts/run_etapa7.py`, `outputs/etapa7/*`, validação `statsmodels` (`~1e-19`) | Pausa + profundidade | **CONCLUÍDA** |
| 8 | Etapa 8 | Gráficos PNG e `relatorio.pdf` em português UTF-8 | `outputs/figuras/fig1..8.png`, `tabela_unica_metricas.csv`, `relatorio.pdf` | Corrigido e validado | **CONCLUÍDA** |
| 9 | Etapa 9 | Paper trading condicional (`WF_CruzamentoPuro_VT40_015` **EXPLORATÓRIA**) | `paper_trading/`, `tests/test_paper_trading.py` (35/35 testes passaram) | **Concluída** | **CONCLUÍDA** |
