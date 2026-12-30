# Project State — Medias_Bitcoin2026

## Posição Atual
- **Fase atual**: **Fase 4 concluída (32/32 testes passaram, 91% cobertura, 0 warnings)** → **STOP obrigatório** aguardando aprovação explícita do usuário para iniciar **Fase 5 (Walk-forward principal)**.
- **Repositório**: `https://github.com/Pdrod09/btc-trend-strategy-v1` (público, `origin` configurado).
- **Especificação**: `especificacao.md` congelada em `2026-12-29` (commit `2f96db8`).
- **Resultados de desempenho reais**: **nenhum executado ainda**.
- **Última atualização**: 2026-12-29

## Bugs Reais Encontrados e Corrigidos na Etapa 4
1. **`src/estatistica.py` (`teste_spa_hansen`)**: centralização sob H0 invertida fazia modelos muito fortes retornarem `p_consistent ~ 0.50`. Corrigido para a fórmula exata de Hansen (2005): `mu_c = d_bar` se `t_k < -limiar` (senão `0`), `mu_l = min(0, d_bar)`, `mu_u = 0`.
2. **`src/posicao.py` (`peso_kelly_no_indice`)**: ruído IEEE-754 em série constante (`var ~ 1e-38 > 0`) fazia Kelly explodir para `1.0`. Corrigido com guarda `var <= 1e-12`.
3. **`src/dados.py` (`salvar_bruto`)**: `DataFrame` com `index.name=None` gravava `Unnamed: 0` em vez de `Date`. Corrigido normalizando índice antes do `to_csv`.
