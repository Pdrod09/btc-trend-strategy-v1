"""Cálculo causal de médias móveis, sinais de direção e grade de pares.

Módulo profundo e puro (sem I/O): toda função depende apenas de dados <= t.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

MMC_GRADE: tuple[int, ...] = (5, 10, 15, 20, 30, 50)
MML_GRADE: tuple[int, ...] = (20, 30, 50, 100, 150, 200)
TipoMedia = Literal["sma", "ema"]


def gerar_grade_pares(
    mmc_grade: tuple[int, ...] = MMC_GRADE,
    mml_grade: tuple[int, ...] = MML_GRADE,
) -> list[tuple[int, int]]:
    """Retorna os 30 pares ordenados (MMc, MMl) com MMc < MMl."""
    return [(c, l) for c in mmc_grade for l in mml_grade if c < l]


def media_movel(precos: pd.Series, janela: int, tipo: TipoMedia = "sma") -> pd.Series:
    """Calcula SMA ou EMA (adjust=False) com aquecimento completo de `janela` dias."""
    if janela <= 0:
        raise ValueError(f"Janela deve ser positiva, recebido: {janela}")
    if tipo == "sma":
        return precos.rolling(window=janela, min_periods=janela).mean()
    if tipo == "ema":
        return precos.ewm(span=janela, adjust=False, min_periods=janela).mean()
    raise ValueError(f"Tipo de média inválido: {tipo!r}. Use 'sma' ou 'ema'.")


def calcular_sinais_brutos(
    precos: pd.Series,
    mmc: int,
    mml: int,
    tipo: TipoMedia = "sma",
    com_direcao: bool = True,
    lag_direcao: int = 3,
) -> pd.DataFrame:
    """Calcula MMc, MMl, s_t, dc_t, dl_t e o sinal agregado (+1, -1, 0 ou NaN).

    Convenção: np.sign(0) == 0, que cai no ramo 'manter estado anterior'.
    """
    if mmc >= mml:
        raise ValueError(f"Exige-se MMc < MMl, recebido ({mmc}, {mml}).")

    curta = media_movel(precos, mmc, tipo=tipo)
    longa = media_movel(precos, mml, tipo=tipo)

    s = np.sign(curta - longa)
    dc = np.sign(curta - curta.shift(lag_direcao))
    dl = np.sign(longa - longa.shift(lag_direcao))

    if com_direcao:
        valido = s.notna() & dc.notna() & dl.notna()
        direcao = pd.Series(np.nan, index=precos.index, dtype=float)
        direcao.loc[valido] = 0.0
        direcao.loc[valido & (s == 1.0) & (dc == 1.0) & (dl == 1.0)] = 1.0
        direcao.loc[valido & (s == -1.0) & (dc == -1.0) & (dl == -1.0)] = -1.0
    else:
        valido = s.notna()
        direcao = pd.Series(np.nan, index=precos.index, dtype=float)
        direcao.loc[valido] = s.loc[valido]

    return pd.DataFrame(
        {
            "mmc": curta,
            "mml": longa,
            "s": s,
            "dc": dc,
            "dl": dl,
            "direcao": direcao,
        },
        index=precos.index,
    )


def aplicar_persistencia(direcao: pd.Series, dias: int = 3) -> pd.Series:
    """Exige +1 ou -1 por `dias` consecutivos para acionar mudança; senão 0."""
    if dias < 1:
        raise ValueError("Número de dias de persistência deve ser >= 1.")
    soma = direcao.rolling(window=dias, min_periods=dias).sum()
    saida = pd.Series(np.nan, index=direcao.index, dtype=float)
    valido = soma.notna()
    saida.loc[valido] = 0.0
    saida.loc[valido & (soma == float(dias))] = 1.0
    saida.loc[valido & (soma == -float(dias))] = -1.0
    return saida


def atualizar_estado(estado_atual: int, sinal: float) -> int:
    """Transição da máquina de estado: +1 compra, -1 caixa, outro mantém."""
    if sinal == 1.0:
        return 1
    if sinal == -1.0:
        return 0
    return estado_atual


def simular_estados(
    direcao: pd.Series,
    datas_decisao: pd.Series,
    estado_inicial: int = 0,
) -> pd.Series:
    """Propaga estado (0=caixa, 1=comprado) ao longo do índice usando datas de decisão."""
    estado = estado_inicial
    vals = direcao.to_numpy(dtype=float)
    dec = datas_decisao.to_numpy(dtype=bool)
    out = np.empty(len(vals), dtype=np.int8)
    for i in range(len(vals)):
        if dec[i]:
            estado = atualizar_estado(estado, vals[i])
        out[i] = estado
    return pd.Series(out, index=direcao.index, name="estado")
