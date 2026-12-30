"""Testes dos módulos src.metricas e src.estatistica."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import estatistica, metricas


def test_metricas_basicas_exatas():
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    rets = pd.Series([0.10, -0.20, 0.05, 0.0], index=idx)
    rf = pd.Series(0.0, index=idx)

    # Capital: 1.0 -> 1.10 -> 0.88 -> 0.924 -> 0.924. MaxDD = 0.88/1.10 - 1 = -0.20
    assert np.isclose(metricas.max_drawdown(rets), -0.20, atol=1e-12)
    fator = 1.10 * 0.80 * 1.05
    assert np.isclose(metricas.cagr(rets, 365), fator ** (365.25 / 365.0) - 1.0, atol=1e-12)

    # Sortino: denominador usa TODOS os N=4 períodos!
    downside_esperado = np.sqrt((0.0**2 + (-0.20) ** 2 + 0.0**2 + 0.0**2) / 4.0)
    sortino_esp = (rets.mean() / downside_esperado) * np.sqrt(252.0)
    assert np.isclose(metricas.sortino(rets, rf), sortino_esp, atol=1e-12)

    # Sharpe constante caixa == 0.0
    assert metricas.sharpe(rf, rf) == 0.0
    assert metricas.calmar(0.10, -0.20) == 0.5
    assert np.isnan(metricas.calmar(0.10, 0.0))


def test_retornos_anuais_marca_parciais():
    idx = pd.date_range("2024-06-01", "2026-03-15", freq="D")
    rets = pd.Series(0.001, index=idx)
    anuais = metricas.retornos_anuais(rets, sinalizar_parciais=True)
    assert list(anuais.index) == ["2024*", "2025", "2026*"]


def test_calcular_metricas_completas_e_sharpe_movel():
    idx = pd.date_range("2020-01-01", periods=300, freq="D")
    datas_sp = idx[idx.day_of_week < 5]
    df_d = pd.DataFrame(
        {
            "ret_bruto": 0.001,
            "ret_liq": 0.0009,
            "peso_inicio": 0.5,
            "estado": 1,
            "turnover": 0.01,
            "custo": 0.000015,
        },
        index=idx,
    )
    rf = pd.Series(0.0001, index=idx)
    trades = pd.DataFrame({"troca_estado": [True, False, True]})
    m = metricas.calcular_metricas_completas(df_d, trades, rf, datas_sp, nome="teste")
    assert m["n_operacoes"] == 2
    assert m["cagr_bruto"] > m["cagr_liq"]
    assert np.isclose(m["arrasto_custos_cagr"], m["cagr_bruto"] - m["cagr_liq"], atol=1e-12)

    r_sp, _, rf_sp, _ = metricas.alinhar_para_sp500(df_d, rf, datas_sp)
    sm = metricas.sharpe_movel_1a(r_sp, rf_sp, janela=60)
    assert sm.iloc[:59].isna().all()
    assert sm.iloc[60:].notna().all()


def test_regressao_newey_west_recupera_alfa_e_beta():
    rng = np.random.default_rng(10)
    t = 1000
    idx = pd.date_range("2018-01-01", periods=t, freq="B")
    rf = pd.Series(0.0001, index=idx)
    r_btc = pd.Series(rng.normal(0.001, 0.03, size=t), index=idx)
    eps = rng.normal(0.0, 0.005, size=t)
    alpha_true = 0.0015
    beta_true = 0.45
    r_est = rf + alpha_true + beta_true * (r_btc - rf) + eps

    res = estatistica.regressao_alfa_newey_west(r_est, r_btc, rf)
    assert abs(res["alfa_diario"] - alpha_true) < 0.0006
    assert abs(res["beta"] - beta_true) < 0.03
    assert res["p_alfa_unilateral"] < 0.01
    assert np.isclose(res["alfa_anualizado"], res["alfa_diario"] * 252.0, atol=1e-12)


def test_bootstrap_estacionario_semente_fixa():
    rng = np.random.default_rng(21)
    idx = pd.date_range("2018-01-01", periods=300, freq="B")
    rf = pd.Series(0.0001, index=idx)
    r_a = pd.Series(rng.normal(0.002, 0.01, size=300), index=idx)
    r_b = pd.Series(rng.normal(0.0005, 0.015, size=300), index=idx)

    res1 = estatistica.bootstrap_diferenca_sharpe(r_a, r_b, rf, n_reps=400, seed=42)
    res2 = estatistica.bootstrap_diferenca_sharpe(r_a, r_b, rf, n_reps=400, seed=42)
    res3 = estatistica.bootstrap_diferenca_sharpe(r_a, r_b, rf, n_reps=400, seed=99)

    assert res1 == res2  # determinismo exato com semente fixa
    assert res1["ic90"] != res3["ic90"]
    assert res1["ic95"][0] <= res1["ic90"][0] <= res1["ic90"][1] <= res1["ic95"][1]


def test_bloco_otimo_fallback():
    assert estatistica.bloco_otimo_politis_white(np.ones(50), fallback=20.0) == 20.0
    assert estatistica.bloco_otimo_politis_white(np.array([1.0, 2.0, 3.0]), fallback=20.0) == 20.0


def test_teste_spa_hansen():
    rng = np.random.default_rng(5)
    t = 400
    idx = pd.date_range("2018-01-01", periods=t, freq="B")
    bench = pd.Series(0.0, index=idx)

    # Um modelo claramente superior
    modelos_fortes = pd.DataFrame(
        {
            "ruim": rng.normal(-0.001, 0.01, size=t),
            "forte": rng.normal(0.005, 0.01, size=t),
        },
        index=idx,
    )
    res_f = estatistica.teste_spa_hansen(modelos_fortes, bench, n_reps=400, seed=42)
    assert res_f["melhor_modelo"] == "forte"
    assert res_f["p_consistent"] < 0.01

    # Mesmo seed -> mesmo resultado
    res_f2 = estatistica.teste_spa_hansen(modelos_fortes, bench, n_reps=400, seed=42)
    assert res_f == res_f2

    # Ruído puro / negativo
    modelos_ruins = pd.DataFrame(
        {"m1": rng.normal(-0.002, 0.01, size=t), "m2": rng.normal(-0.001, 0.01, size=t)},
        index=idx,
    )
    res_r = estatistica.teste_spa_hansen(modelos_ruins, bench, n_reps=400, seed=42)
    assert res_r["p_consistent"] > 0.50


def test_n_efetivo_e_dsr():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 0.01, size=500)
    # 4 cópias idênticas -> N_efetivo == 1
    df_identico = pd.DataFrame({"a": x, "b": x, "c": x, "d": x})
    ne_id = estatistica.n_efetivo_correlacao(df_identico)
    assert np.isclose(ne_id["n_efetivo"], 1.0, atol=1e-6)

    # DSR com N=1 => sr_0=0, confere fórmula com curtose bruta (fisher=False)
    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    r = pd.Series(0.0015 + x, index=idx)
    rf = pd.Series(0.0, index=idx)
    dsr_1 = estatistica.calcular_dsr(r, rf, n_trials=1, var_sharpes_por_pregao=0.002)
    dsr_50 = estatistica.calcular_dsr(r, rf, n_trials=50, var_sharpes_por_pregao=0.002)

    assert dsr_1["sr_0_esperado_max"] == 0.0
    assert np.isclose(dsr_1["curtose_bruta"], stats.kurtosis(r, fisher=False, bias=False), atol=1e-12)
    assert dsr_50["dsr"] < dsr_1["dsr"]  # penaliza múltiplos testes!
