"""Inferência estatística: Newey-West (1994), Bootstrap Estacionário, SPA de Hansen e DSR.

Implementação enxuta em numpy/scipy (sem dependências pesadas), com semente fixa
para reprodutibilidade integral. Na Etapa 7 o resultado de Newey-West pode ser
conferido contra `statsmodels` como verificação cruzada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_MASCHERONI: float = 0.5772156649015329
PREGOES_ANO: int = 252


def lag_newey_west_1994(v: np.ndarray) -> int:
    """Seleção automática de lag (bandwidth) de Newey-West (1994), kernel de Bartlett."""
    v = np.asarray(v, dtype=float)
    v = v - np.mean(v)
    t = len(v)
    if t < 4:
        return 0
    m = int(np.floor(4.0 * ((t / 100.0) ** (2.0 / 9.0))))
    m = min(m, t - 1)
    s0 = float(np.dot(v, v) / t)
    s1 = 0.0
    for j in range(1, m + 1):
        gj = float(np.dot(v[j:], v[:-j]) / t)
        s0 += 2.0 * gj
        s1 += 2.0 * j * gj
    if s0 <= 0.0 or not np.isfinite(s0) or not np.isfinite(s1) or s1 == 0.0:
        return 0
    gamma = 1.1447 * (((s1 / s0) ** 2) ** (1.0 / 3.0))
    lag = int(np.floor(gamma * (t ** (1.0 / 3.0))))
    return max(0, min(lag, t - 1))


def variancia_longo_prazo_bartlett(x: np.ndarray, lag: int | None = None) -> float:
    """Estimador HAC de Bartlett para a variância assintótica da média * T."""
    x = np.asarray(x, dtype=float)
    xc = x - np.mean(x)
    t = len(xc)
    if t < 2:
        return 0.0
    l_use = lag_newey_west_1994(xc) if lag is None else max(0, min(int(lag), t - 1))
    var_lp = float(np.dot(xc, xc) / t)
    for j in range(1, l_use + 1):
        peso = 1.0 - j / (l_use + 1.0)
        cov_j = float(np.dot(xc[j:], xc[:-j]) / t)
        var_lp += 2.0 * peso * cov_j
    return max(0.0, var_lp)


def regressao_alfa_newey_west(
    r_estrategia: pd.Series,
    r_btc: pd.Series,
    rf: pd.Series,
    lags: int | None = None,
    pregoes_ano: int = PREGOES_ANO,
) -> dict:
    """Regressão R_e - r = alpha + beta (R_btc - r) + eps com erros Newey-West."""
    df = pd.concat(
        [r_estrategia.rename("re"), r_btc.rename("rb"), rf.rename("rf")],
        axis=1,
    ).dropna()
    y = (df["re"] - df["rf"]).to_numpy(dtype=float)
    x_mkt = (df["rb"] - df["rf"]).to_numpy(dtype=float)
    t = len(y)
    if t < 5:
        raise ValueError("Observações insuficientes para regressão Newey-West.")

    X = np.column_stack([np.ones(t), x_mkt])
    xtx_inv = np.linalg.inv(X.T @ X)
    coef = xtx_inv @ (X.T @ y)
    resid = y - X @ coef

    # Se estratégia for idêntica a caixa ou constante, evita erro numérico.
    if np.allclose(resid, 0.0):
        return {
            "alfa_diario": float(coef[0]),
            "alfa_anualizado": float(coef[0] * pregoes_ano),
            "beta": float(coef[1]),
            "se_alfa": 0.0,
            "t_alfa": 0.0,
            "p_alfa_unilateral": 0.5,
            "p_alfa_bilateral": 1.0,
            "lags_nw": 0,
            "r2": 1.0,
            "n_obs": int(t),
        }

    # Seleção automática de lag (Newey-West 1994) usando escore da regressão.
    l_use = lag_newey_west_1994(resid) if lags is None else max(0, min(int(lags), t - 1))
    scores = X * resid[:, None]
    S = (scores.T @ scores) / t
    for j in range(1, l_use + 1):
        peso = 1.0 - j / (l_use + 1.0)
        gamma_j = (scores[j:].T @ scores[:-j]) / t
        S += peso * (gamma_j + gamma_j.T)

    cov = t * (xtx_inv @ S @ xtx_inv)
    se_alfa = float(np.sqrt(max(0.0, cov[0, 0])))
    t_alfa = float(coef[0] / se_alfa) if se_alfa > 0.0 else 0.0
    df_t = max(1, t - 2)
    p_uni = float(1.0 - stats.t.cdf(t_alfa, df=df_t))
    p_bi = float(2.0 * (1.0 - stats.t.cdf(abs(t_alfa), df=df_t)))

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0.0 else 0.0

    return {
        "alfa_diario": float(coef[0]),
        "alfa_anualizado": float(coef[0] * pregoes_ano),
        "beta": float(coef[1]),
        "se_alfa": se_alfa,
        "t_alfa": t_alfa,
        "p_alfa_unilateral": p_uni,
        "p_alfa_bilateral": p_bi,
        "lags_nw": int(l_use),
        "r2": float(r2),
        "n_obs": int(t),
    }


def _janela_flat_top(u: np.ndarray) -> np.ndarray:
    a = np.abs(u)
    w = np.zeros_like(a, dtype=float)
    w[a <= 0.5] = 1.0
    mid = (a > 0.5) & (a <= 1.0)
    w[mid] = 2.0 * (1.0 - a[mid])
    return w


def bloco_otimo_politis_white(x: np.ndarray, fallback: float = 20.0) -> float:
    """Tamanho médio ótimo de bloco (Politis & White 2004 / Patton et al. 2009)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    t = len(x)
    if t < 20 or np.std(x, ddof=1) == 0.0:
        return fallback

    xc = x - np.mean(x)
    # Estimação da autocorrelação máxima significativa (K_N).
    kn = max(5, int(np.sqrt(np.log10(t))))
    m_max = min(int(np.ceil(np.sqrt(t))) + kn, t // 3)
    if m_max <= kn:
        return fallback

    limiar = 2.0 * np.sqrt(np.log10(t) / t)
    r0 = float(np.dot(xc, xc) / t)
    if r0 <= 0.0:
        return fallback

    acfs = np.array([float(np.dot(xc[k:], xc[:-k]) / t) / r0 for k in range(1, m_max + 1)])
    m_hat = 1
    for k in range(len(acfs) - kn + 1):
        if np.all(np.abs(acfs[k : k + kn]) < limiar):
            m_hat = k + 1
            break
    else:
        m_hat = max(1, m_max - kn)

    m_trunc = min(2 * m_hat, t - 1)
    ks = np.arange(1, m_trunc + 1, dtype=float)
    ws = _janela_flat_top(ks / m_trunc)
    covs = np.array([float(np.dot(xc[int(k) :], xc[: -int(k)]) / t) for k in ks])

    g_hat = 2.0 * float(np.sum(ws * ks * covs))
    d_sb = 2.0 * ((r0 + 2.0 * float(np.sum(ws * covs))) ** 2)
    if d_sb <= 0.0 or not np.isfinite(g_hat) or not np.isfinite(d_sb) or g_hat == 0.0:
        return fallback

    b_opt = ((2.0 * (g_hat**2)) / d_sb) ** (1.0 / 3.0) * (t ** (1.0 / 3.0))
    if not np.isfinite(b_opt) or b_opt < 1.0:
        return fallback
    return float(min(b_opt, min(t / 2.0, 200.0)))


def gerar_indices_bootstrap_estacionario(
    n: int,
    b_medio: float,
    n_reps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Gera matriz (n_reps, n) de índices pelo bootstrap estacionário (Politis & Romano)."""
    p = min(1.0, max(1.0 / max(b_medio, 1.0), 1e-6))
    indices = np.empty((n_reps, n), dtype=np.int32)
    indices[:, 0] = rng.integers(0, n, size=n_reps, dtype=np.int32)
    novos_blocos = rng.random((n_reps, n - 1)) < p
    inicios_aleatorios = rng.integers(0, n, size=(n_reps, n - 1), dtype=np.int32)
    for t in range(1, n):
        m = novos_blocos[:, t - 1]
        indices[:, t] = np.where(m, inicios_aleatorios[:, t - 1], (indices[:, t - 1] + 1) % n)
    return indices


def bootstrap_diferenca_sharpe(
    r_a: pd.Series,
    r_b: pd.Series,
    rf: pd.Series,
    n_reps: int = 10_000,
    seed: int = 42,
    b_medio: float | None = None,
    pregoes_ano: int = PREGOES_ANO,
    chunk_size: int = 1_000,
) -> dict:
    """Bootstrap estacionário pareado da diferença de Sharpe anualizado (A - B)."""
    df = pd.concat([r_a.rename("a"), r_b.rename("b"), rf.rename("rf")], axis=1).dropna()
    ex_a = (df["a"] - df["rf"]).to_numpy(dtype=float)
    ex_b = (df["b"] - df["rf"]).to_numpy(dtype=float)
    t = len(ex_a)
    if t < 10:
        raise ValueError("Observações insuficientes para bootstrap de Sharpe.")

    std_a = float(np.std(ex_a, ddof=1))
    std_b = float(np.std(ex_b, ddof=1))
    fator = float(np.sqrt(pregoes_ano))
    sr_a = float(np.mean(ex_a) / std_a * fator) if std_a > 0.0 else 0.0
    sr_b = float(np.mean(ex_b) / std_b * fator) if std_b > 0.0 else 0.0
    diff_obs = sr_a - sr_b

    b_use = bloco_otimo_politis_white(ex_a - ex_b) if b_medio is None else float(b_medio)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_reps, dtype=float)

    pos = 0
    while pos < n_reps:
        bs = min(chunk_size, n_reps - pos)
        idx = gerar_indices_bootstrap_estacionario(t, b_use, bs, rng)
        sa = ex_a[idx]
        sb = ex_b[idx]
        sd_a = sa.std(axis=1, ddof=1)
        sd_b = sb.std(axis=1, ddof=1)
        sra_b = np.where(sd_a > 0.0, sa.mean(axis=1) / sd_a * fator, 0.0)
        srb_b = np.where(sd_b > 0.0, sb.mean(axis=1) / sd_b * fator, 0.0)
        diffs[pos : pos + bs] = sra_b - srb_b
        pos += bs

    ic90 = (float(np.percentile(diffs, 5.0)), float(np.percentile(diffs, 95.0)))
    ic95 = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    # Valor-p unilateral (H0: diff <= 0) via bootstrap centrado.
    p_uni = float(np.mean((diffs - diff_obs) >= diff_obs))

    return {
        "sharpe_a": sr_a,
        "sharpe_b": sr_b,
        "diff_observada": diff_obs,
        "ic90": ic90,
        "ic95": ic95,
        "h4_aprovada": bool(ic90[0] > 0.0),
        "p_unilateral_centrado": p_uni,
        "b_medio": b_use,
        "n_reps": int(n_reps),
        "seed": int(seed),
        "n_obs": int(t),
    }


def teste_spa_hansen(
    retornos_modelos: pd.DataFrame,
    retorno_benchmark: pd.Series,
    n_reps: int = 10_000,
    seed: int = 42,
    b_medio: float | None = None,
    chunk_size: int = 500,
) -> dict:
    """Teste SPA de Hansen (2005) sobre K modelos contra um benchmark."""
    alinhado = retornos_modelos.join(retorno_benchmark.rename("__bench__"), how="inner").dropna()
    bench = alinhado.pop("__bench__").to_numpy(dtype=float)
    nomes = list(alinhado.columns)
    d = alinhado.to_numpy(dtype=float) - bench[:, None]
    t, k = d.shape
    if t < 20 or k < 1:
        raise ValueError("Dados insuficientes para o teste SPA de Hansen.")

    d_bar = d.mean(axis=0)
    omega = np.array([np.sqrt(variancia_longo_prazo_bartlett(d[:, j])) for j in range(k)], dtype=float)
    validos = omega > 1e-12
    if not np.any(validos):
        return {
            "t_spa": 0.0,
            "p_consistent": 1.0,
            "p_lower": 1.0,
            "p_upper": 1.0,
            "melhor_modelo": nomes[0],
            "b_medio": 20.0 if b_medio is None else float(b_medio),
            "n_modelos": int(k),
            "n_obs": int(t),
        }

    sqrt_t = float(np.sqrt(t))
    t_vals = np.zeros(k, dtype=float)
    t_vals[validos] = sqrt_t * d_bar[validos] / omega[validos]
    t_spa = float(max(0.0, np.max(t_vals)))
    melhor_idx = int(np.argmax(t_vals))

    # Centralizações de Hansen (2005) sob H0: E[d_k] <= 0.
    # - Consistente (p_consistent): mantém d_bar < 0 se t_k < -sqrt(2 log log T); zera demais.
    # - Inferior / liberal (p_lower): mantém todo d_bar < 0; zera d_bar >= 0.
    # - Superior / conservador (p_upper, Reality Check): zera todos.
    limiar = float(np.sqrt(2.0 * np.log(max(np.log(t), 1.0001))))
    mu_c = np.where(t_vals < -limiar, d_bar, 0.0)
    mu_l = np.minimum(0.0, d_bar)
    mu_u = np.zeros_like(d_bar)

    b_use = bloco_otimo_politis_white(d[:, melhor_idx]) if b_medio is None else float(b_medio)
    rng = np.random.default_rng(seed)

    # Estatísticas bootstrap vetorizadas em blocos.
    cnt_c = cnt_l = cnt_u = 0
    pos = 0
    inv_omega = np.where(validos, 1.0 / np.where(validos, omega, 1.0), 0.0)
    while pos < n_reps:
        bs = min(chunk_size, n_reps - pos)
        idx = gerar_indices_bootstrap_estacionario(t, b_use, bs, rng)
        d_bar_b = d[idx].mean(axis=1)  # (bs, k)
        zc = (d_bar_b - d_bar + mu_c) * (sqrt_t * inv_omega)
        zl = (d_bar_b - d_bar + mu_l) * (sqrt_t * inv_omega)
        zu = (d_bar_b - d_bar + mu_u) * (sqrt_t * inv_omega)
        cnt_c += int(np.sum(np.maximum(0.0, zc.max(axis=1)) >= t_spa))
        cnt_l += int(np.sum(np.maximum(0.0, zl.max(axis=1)) >= t_spa))
        cnt_u += int(np.sum(np.maximum(0.0, zu.max(axis=1)) >= t_spa))
        pos += bs

    return {
        "t_spa": t_spa,
        "p_consistent": float(cnt_c / n_reps),
        "p_lower": float(cnt_l / n_reps),
        "p_upper": float(cnt_u / n_reps),
        "melhor_modelo": nomes[melhor_idx],
        "b_medio": b_use,
        "n_modelos": int(k),
        "n_obs": int(t),
    }


def n_efetivo_correlacao(retornos_df: pd.DataFrame) -> dict:
    """Estima N_efetivo via razão de participação dos autovalores da matriz de correlação."""
    stds = retornos_df.std(ddof=1)
    ativas = retornos_df.loc[:, stds > 0.0].dropna(how="any")
    k_total = int(retornos_df.shape[1])
    k_ativas = int(ativas.shape[1])
    if k_ativas <= 1:
        return {"n_bruto": k_total, "n_ativas": k_ativas, "n_efetivo": float(k_ativas), "rho_medio": 1.0}

    corr = np.corrcoef(ativas.to_numpy(dtype=float), rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    autovalores = np.maximum(0.0, np.linalg.eigvalsh(corr))
    soma = float(np.sum(autovalores))
    soma_q = float(np.sum(autovalores**2))
    n_eff = float((soma**2) / soma_q) if soma_q > 0.0 else float(k_ativas)

    tri = np.triu_indices(k_ativas, k=1)
    rho_medio = float(np.mean(corr[tri]))
    return {
        "n_bruto": k_total,
        "n_ativas": k_ativas,
        "n_efetivo": n_eff,
        "rho_medio": rho_medio,
    }


def calcular_dsr(
    retornos_sp: pd.Series,
    rf_sp: pd.Series,
    n_trials: float,
    var_sharpes_por_pregao: float,
) -> dict:
    """Deflated Sharpe Ratio (Bailey & López de Prado 2014).

    Usa Sharpe por pregão (não anualizado) e curtose bruta (normal = 3, fisher=False).
    """
    ex = (retornos_sp - rf_sp.reindex(retornos_sp.index)).dropna().to_numpy(dtype=float)
    t = len(ex)
    if t < 4:
        raise ValueError("Observações insuficientes para DSR.")

    std = float(np.std(ex, ddof=1))
    sr_hat = float(np.mean(ex) / std) if std > 0.0 else 0.0
    skew = float(stats.skew(ex, bias=False)) if std > 0.0 else 0.0
    kurt = float(stats.kurtosis(ex, fisher=False, bias=False)) if std > 0.0 else 3.0

    if n_trials > 1.0 and var_sharpes_por_pregao > 0.0:
        sr_0 = float(
            np.sqrt(var_sharpes_por_pregao)
            * (
                (1.0 - EULER_MASCHERONI) * stats.norm.ppf(1.0 - 1.0 / n_trials)
                + EULER_MASCHERONI * stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
            )
        )
    else:
        sr_0 = 0.0

    denom_sq = max(1e-12, 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat**2))
    z = (sr_hat - sr_0) * np.sqrt(t - 1.0) / np.sqrt(denom_sq)
    dsr = float(stats.norm.cdf(z))

    return {
        "dsr": dsr,
        "sr_por_pregao": sr_hat,
        "sr_0_esperado_max": sr_0,
        "skewness": skew,
        "curtose_bruta": kurt,
        "n_trials": float(n_trials),
        "n_obs": int(t),
    }
