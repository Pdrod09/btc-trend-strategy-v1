"""Métricas de desempenho e risco (calendário S&P 500 + notas diárias)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.dados import compor_no_calendario

DIAS_ANO_CAGR: float = 365.25
PREGOES_ANO: int = 252


def curva_capital(retornos: pd.Series, capital_inicial: float = 1.0) -> pd.Series:
    """Retorna a curva de capital acumulada a partir de retornos simples."""
    return capital_inicial * (1.0 + retornos).cumprod()


def serie_drawdown(retornos: pd.Series) -> pd.Series:
    """Retorna a série de drawdown (<= 0) partindo de capital inicial 1.0."""
    eq = curva_capital(retornos, capital_inicial=1.0)
    pico = pd.concat([pd.Series([1.0], index=[eq.index[0] - pd.Timedelta(days=1)]), eq]).cummax()
    pico = pico.iloc[1:]
    pico.index = eq.index
    return eq / pico - 1.0


def max_drawdown(retornos: pd.Series) -> float:
    """Retorna o drawdown máximo (valor negativo ou 0.0)."""
    if retornos.empty:
        return 0.0
    return float(serie_drawdown(retornos).min())


def cagr(retornos: pd.Series, n_dias_corridos: int) -> float:
    """Taxa composta anualizada em base de 365,25 dias corridos."""
    if retornos.empty or n_dias_corridos <= 0:
        return 0.0
    fator_final = float((1.0 + retornos).prod())
    if fator_final <= 0.0:
        return -1.0
    return float(fator_final ** (DIAS_ANO_CAGR / n_dias_corridos) - 1.0)


def volatilidade_anualizada(retornos_sp: pd.Series, pregoes_ano: int = PREGOES_ANO) -> float:
    """Desvio padrão amostral dos retornos nas datas S&P 500 anualizado por sqrt(252)."""
    if len(retornos_sp) < 2:
        return 0.0
    return float(retornos_sp.std(ddof=1) * np.sqrt(pregoes_ano))


def sharpe_por_pregao(retornos_sp: pd.Series, rf_sp: pd.Series) -> float:
    """Sharpe por pregão (não anualizado), usado no DSR."""
    ex = retornos_sp - rf_sp.reindex(retornos_sp.index)
    if len(ex) < 2:
        return 0.0
    std = float(ex.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return 0.0
    return float(ex.mean() / std)


def sharpe(
    retornos_sp: pd.Series,
    rf_sp: pd.Series,
    pregoes_ano: int = PREGOES_ANO,
) -> float:
    """Sharpe anualizado (excesso sobre DTB3 composto, fator sqrt(252))."""
    return float(sharpe_por_pregao(retornos_sp, rf_sp) * np.sqrt(pregoes_ano))


def sortino(
    retornos_sp: pd.Series,
    rf_sp: pd.Series,
    pregoes_ano: int = PREGOES_ANO,
) -> float:
    """Sortino anualizado usando todos os N períodos no denominador da semivariância."""
    ex = (retornos_sp - rf_sp.reindex(retornos_sp.index)).to_numpy(dtype=float)
    if len(ex) < 2:
        return 0.0
    downside = float(np.sqrt(np.mean(np.minimum(0.0, ex) ** 2)))
    media = float(np.mean(ex))
    if downside == 0.0:
        return 0.0 if media <= 0.0 else float(np.inf)
    return float((media / downside) * np.sqrt(pregoes_ano))


def calmar(cagr_val: float, mdd: float) -> float:
    """Razão Calmar = CAGR / |MaxDrawdown|."""
    if mdd >= 0.0:
        return float(np.nan)
    return float(cagr_val / abs(mdd))


def alinhar_para_sp500(
    df_diario: pd.DataFrame,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.DatetimeIndex]:
    """Compõe retornos líquido, bruto e DTB3 entre datas de pregão do S&P 500."""
    ini = df_diario.index[0]
    fim = df_diario.index[-1]
    datas_sub = datas_sp500[(datas_sp500 >= ini) & (datas_sp500 <= fim)]
    r_liq_sp = compor_no_calendario(df_diario["ret_liq"], datas_sub)
    r_bruto_sp = compor_no_calendario(df_diario["ret_bruto"], datas_sub)
    rf_sp = compor_no_calendario(rf_diario.reindex(df_diario.index), datas_sub)
    return r_liq_sp, r_bruto_sp, rf_sp, datas_sub


def calcular_metricas_completas(
    df_diario: pd.DataFrame,
    df_trades: pd.DataFrame | None,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
    nome: str = "",
) -> dict:
    """Calcula tabela completa de métricas líquidas/brutas no calendário S&P 500."""
    r_liq_sp, r_bruto_sp, rf_sp, datas_sub = alinhar_para_sp500(df_diario, rf_diario, datas_sp500)
    n_dias_sp = int((datas_sub[-1] - datas_sub[0]).days)
    n_dias_total = int((df_diario.index[-1] - df_diario.index[0]).days) + 1
    anos_corridos = n_dias_total / DIAS_ANO_CAGR

    cagr_liq_val = cagr(r_liq_sp, n_dias_sp)
    cagr_bruto_val = cagr(r_bruto_sp, n_dias_sp)
    mdd_sp = max_drawdown(r_liq_sp)
    mdd_diario = max_drawdown(df_diario["ret_liq"])
    sr_liq = sharpe(r_liq_sp, rf_sp)
    sr_bruto = sharpe(r_bruto_sp, rf_sp)

    n_ops = int(df_trades["troca_estado"].sum()) if (df_trades is not None and not df_trades.empty) else 0
    turnover_anual = float(df_diario["turnover"].sum() / anos_corridos) if "turnover" in df_diario else 0.0
    custo_anual = float(df_diario["custo"].sum() / anos_corridos) if "custo" in df_diario else 0.0
    tempo_inv = float((df_diario["estado"] == 1).mean()) if "estado" in df_diario else 1.0
    exp_media = float(df_diario["peso_inicio"].mean()) if "peso_inicio" in df_diario else 1.0

    return {
        "nome": nome,
        "inicio": datas_sub[0].strftime("%Y-%m-%d"),
        "fim": datas_sub[-1].strftime("%Y-%m-%d"),
        "n_pregoes": int(len(r_liq_sp)),
        "anos_corridos": round(n_dias_sp / DIAS_ANO_CAGR, 3),
        "retorno_total_liq": float((1.0 + r_liq_sp).prod() - 1.0),
        "cagr_liq": cagr_liq_val,
        "cagr_bruto": cagr_bruto_val,
        "vol_anual": volatilidade_anualizada(r_liq_sp),
        "max_dd_sp500": mdd_sp,
        "max_dd_diario": mdd_diario,
        "sharpe_liq": sr_liq,
        "sharpe_bruto": sr_bruto,
        "sharpe_por_pregao": sharpe_por_pregao(r_liq_sp, rf_sp),
        "sortino_liq": sortino(r_liq_sp, rf_sp),
        "calmar_liq": calmar(cagr_liq_val, mdd_sp),
        "n_operacoes": n_ops,
        "turnover_anual": turnover_anual,
        "arrasto_custos_cagr": cagr_bruto_val - cagr_liq_val,
        "custo_total_anualizado": custo_anual,
        "tempo_investido": tempo_inv,
        "exposicao_media": exp_media,
    }


def retornos_anuais(
    retornos_diarios: pd.Series,
    sinalizar_parciais: bool = True,
) -> pd.Series:
    """Agrupa retornos diários compostos por ano, marcando anos incompletos com `*`."""
    por_ano = (1.0 + retornos_diarios).groupby(retornos_diarios.index.year).prod() - 1.0
    if not sinalizar_parciais:
        return por_ano
    rotulos = []
    for ano in por_ano.index:
        datas_ano = retornos_diarios.index[retornos_diarios.index.year == ano]
        parcial = (
            datas_ano[0] > pd.Timestamp(year=ano, month=1, day=2)
            or datas_ano[-1] < pd.Timestamp(year=ano, month=12, day=30)
        )
        rotulos.append(f"{ano}*" if parcial else str(ano))
    por_ano.index = rotulos
    return por_ano


def sharpe_movel_1a(
    retornos_sp: pd.Series,
    rf_sp: pd.Series,
    janela: int = PREGOES_ANO,
) -> pd.Series:
    """Sharpe anualizado móvel de 1 ano (252 pregões)."""
    ex = retornos_sp - rf_sp.reindex(retornos_sp.index)
    media = ex.rolling(window=janela, min_periods=janela).mean()
    std = ex.rolling(window=janela, min_periods=janela).std(ddof=1)
    sr = (media / std.replace(0.0, np.nan)) * np.sqrt(PREGOES_ANO)
    sr.name = "sharpe_movel_1a"
    return sr
