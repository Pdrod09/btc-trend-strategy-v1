"""Dimensionamento de posição causal: Volatility Targeting, Fixo 100% e Kelly."""

from __future__ import annotations

import numpy as np
import pandas as pd

VOL_ALVO_PADRAO: float = 0.40
JANELA_VOL_DIAS: int = 30
JANELA_KELLY_DIAS: int = 365
MIN_DIAS_KELLY: int = 90
DIAS_ANO_CRIPTO: int = 365


def calcular_vol_anualizada(
    retornos: pd.Series,
    janela: int = JANELA_VOL_DIAS,
    dias_ano: int = DIAS_ANO_CRIPTO,
) -> pd.Series:
    """Desvio padrão amostral (ddof=1) dos últimos `janela` retornos simples * sqrt(365)."""
    return retornos.rolling(window=janela, min_periods=janela).std(ddof=1) * np.sqrt(dias_ano)


def peso_vol_targeting_escalar(sigma_t: float, vol_alvo: float = VOL_ALVO_PADRAO) -> float:
    """Retorna min(1, vol_alvo / sigma_t); se sigma_t inválido ou <= 0, retorna 0."""
    if not np.isfinite(sigma_t) or sigma_t <= 0.0:
        return 0.0
    return float(min(1.0, vol_alvo / sigma_t))


def peso_vol_targeting(
    vol_anualizada: pd.Series,
    vol_alvo: float = VOL_ALVO_PADRAO,
) -> pd.Series:
    """Versão vetorizada de `peso_vol_targeting_escalar`."""
    arr = vol_anualizada.to_numpy(dtype=float)
    valido = np.isfinite(arr) & (arr > 0.0)
    pesos = np.zeros(len(arr), dtype=float)
    pesos[valido] = np.minimum(1.0, vol_alvo / arr[valido])
    return pd.Series(pesos, index=vol_anualizada.index, name="peso_vt")


def peso_kelly_no_indice(
    retornos_arr: np.ndarray,
    rf_arr: np.ndarray,
    investido_100pct_arr: np.ndarray,
    idx: int,
    lambda_kelly: float,
    janela: int = JANELA_KELLY_DIAS,
    min_dias_comprados: int = MIN_DIAS_KELLY,
) -> float:
    """Calcula fração de Kelly fracionário usando janela [idx-janela+1, idx].

    Usa apenas os dias em que a regra 100% esteve efetivamente comprada (retornos brutos).
    Com menos de `min_dias_comprados` ou variância <= 0, retorna 0.0.
    """
    inicio = max(0, idx - janela + 1)
    fim = idx + 1
    mask = investido_100pct_arr[inicio:fim] == 1
    n_comprado = int(mask.sum())
    if n_comprado < min_dias_comprados:
        return 0.0

    rets = retornos_arr[inicio:fim][mask]
    rfs = rf_arr[inicio:fim][mask]
    if not (np.all(np.isfinite(rets)) and np.all(np.isfinite(rfs))):
        return 0.0

    var = float(np.var(rets, ddof=1))
    if not np.isfinite(var) or var <= 1e-12:
        return 0.0

    mu = float(np.mean(rets))
    r_medio = float(np.mean(rfs))
    frac = lambda_kelly * (mu - r_medio) / var
    if not np.isfinite(frac):
        return 0.0
    return float(min(1.0, max(0.0, frac)))
