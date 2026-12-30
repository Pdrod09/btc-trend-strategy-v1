"""Testes críticos de execução manual, custos 0,15%, anti-lookahead e variantes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import backtest, dados


def test_exemplo_manual_execucao_drift_e_custo():
    """Confere à mão: decisão t, execução em t+1 pós-drift, custo 0,15%, rendimento t+2."""
    # Série de 6 dias: d0=base, d1=decisão entrada, d2=execução entrada,
    # d3=rendimento c/ drift, d4=decisão saída, d5=execução saída.
    datas = pd.date_range("2020-01-01", periods=6, freq="D")
    rets = np.array([0.0, 0.0, 0.05, 0.10, -0.02, 0.04])
    rf = np.full(6, 0.001)
    c = 0.0015

    # Força duas decisões diretas:
    # - d1 (idx=1): alvo w=0.50 -> executa no fechamento de d2 (idx=2)
    # - d4 (idx=4): alvo w=0.00 -> executa no fechamento de d5 (idx=5)
    decisoes = {1: 0.50, 4: 0.00}
    cfg = backtest.ConfigBacktest(custo_one_way=c, lag_execucao=1)

    df, trades = backtest._rodar_loop_execucao(
        datas=datas,
        rets_arr=rets,
        rf_arr=rf,
        decisoes_peso=decisoes,
        agenda_pares=None,
        sinais_por_par={},
        investido_100_por_par=None,
        pesos_vt_arr=np.zeros(6),
        cfg=cfg,
        data_ancora=datas[0],
        inicio=datas[0],
        fim=datas[-1],
    )

    # Dia 0 e 1: 100% caixa -> rende rf = 0.001
    assert np.isclose(df.iloc[0]["ret_liq"], 0.001, atol=1e-12)
    assert np.isclose(df.iloc[1]["ret_liq"], 0.001, atol=1e-12)

    # Dia 2 (execução entrada t+1): ainda rendeu rf; compra 0.50 com custo 0.0015 * 0.50
    rb2 = 0.001
    rl2 = (1.0 + rb2) * (1.0 - c * 0.50) - 1.0
    assert np.isclose(df.iloc[2]["ret_bruto"], rb2, atol=1e-12)
    assert np.isclose(df.iloc[2]["ret_liq"], rl2, atol=1e-12)
    assert np.isclose(df.iloc[2]["custo"], c * 0.50, atol=1e-12)
    assert np.isclose(df.iloc[2]["turnover"], 0.50, atol=1e-12)

    # Dia 3 (t+2): posição 0.50 rende r=0.10 e rf=0.001; sofre drift!
    rb3 = 0.50 * 0.10 + 0.50 * 0.001
    w3 = (0.50 * 1.10) / (1.0 + rb3)
    assert np.isclose(df.iloc[3]["ret_bruto"], rb3, atol=1e-12)
    assert np.isclose(df.iloc[3]["ret_liq"], rb3, atol=1e-12)
    assert np.isclose(df.iloc[3]["peso_fim"], w3, atol=1e-12)

    # Dia 4: peso inicial w3, rende r=-0.02 e rf=0.001; sofre drift para w4!
    rb4 = w3 * (-0.02) + (1.0 - w3) * 0.001
    w4 = (w3 * 0.98) / (1.0 + rb4)
    assert np.isclose(df.iloc[4]["ret_bruto"], rb4, atol=1e-12)
    assert np.isclose(df.iloc[4]["peso_fim"], w4, atol=1e-12)

    # Dia 5 (execução saída): rende com w4, depois sofre drift para w5 e vende |0 - w5|
    rb5 = w4 * 0.04 + (1.0 - w4) * 0.001
    w5 = (w4 * 1.04) / (1.0 + rb5)
    custo5 = c * w5
    rl5 = (1.0 + rb5) * (1.0 - custo5) - 1.0
    assert np.isclose(df.iloc[5]["ret_bruto"], rb5, atol=1e-12)
    assert np.isclose(df.iloc[5]["custo"], custo5, atol=1e-12)
    assert np.isclose(df.iloc[5]["turnover"], w5, atol=1e-12)
    assert np.isclose(df.iloc[5]["ret_liq"], rl5, atol=1e-12)

    # Trades: 2 trocas de estado nas datas de execução corretas (d2 e d5)
    assert len(trades) == 2
    assert list(trades["data_execucao"]) == [datas[2], datas[5]]
    assert int(trades["troca_estado"].sum()) == 2


def test_rebalanceamento_enquanto_comprado_nao_conta_operacao():
    """Rebalancear VT mantendo estado comprado cobra custo e turnover, mas n_ops=0."""
    datas = pd.date_range("2020-01-01", periods=5, freq="D")
    rets = np.zeros(5)
    rf = np.zeros(5)
    cfg = backtest.ConfigBacktest(custo_one_way=0.0015)

    # Entra em idx=0 (exec 1, w=0.5), rebalanceia em idx=2 (exec 3, w=0.8)
    df, trades = backtest._rodar_loop_execucao(
        datas=datas,
        rets_arr=rets,
        rf_arr=rf,
        decisoes_peso={0: 0.5, 2: 0.8},
        agenda_pares=None,
        sinais_por_par={},
        investido_100_por_par=None,
        pesos_vt_arr=np.zeros(5),
        cfg=cfg,
        data_ancora=datas[0],
        inicio=datas[0],
        fim=datas[-1],
    )
    assert len(trades) == 2
    assert int(trades["troca_estado"].sum()) == 1  # só a entrada
    assert np.isclose(df["turnover"].sum(), 0.5 + 0.3, atol=1e-12)
    assert np.isclose(df["custo"].sum(), 0.0015 * 0.8, atol=1e-12)


def _serie_sintetica(n: int = 2400, seed: int = 123) -> tuple[pd.Series, pd.Series, pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=n, freq="D")
    # Tendência alternada realista para gerar sinais de compra e venda.
    drift = np.where((np.arange(n) // 180) % 2 == 0, 0.0025, -0.0018)
    rets = drift + rng.normal(0.0, 0.025, size=n)
    precos = pd.Series(100.0 * np.cumprod(1.0 + rets), index=idx, name="Close")
    rf = pd.Series(0.02 / 365.0, index=idx, name="rf_diario")
    datas_sp = idx[idx.day_of_week < 5]
    return precos, rf, datas_sp


def test_anti_lookahead_walk_forward_e_decisoes():
    """Alterar preços após `corte` não muda pares escolhidos nem decisões/retornos <= corte."""
    precos, rf, datas_sp = _serie_sintetica(n=2400, seed=123)
    ancora = dados.data_inicial_indicadores(precos, mml_max=200, lag_direcao=3)
    inicio_oos = ancora + pd.DateOffset(years=3)
    fim = precos.index[-1]
    corte = inicio_oos + pd.DateOffset(years=1) + pd.Timedelta(days=100)

    # Perturba violentamente preços estritamente após `corte`.
    precos_mod = precos.copy()
    precos_mod.loc[precos_mod.index > corte] *= 10.0

    cfg = backtest.ConfigBacktest(metodo_tamanho="vt", vol_alvo=0.40, custo_one_way=0.0015)
    pares_sub = [(5, 20), (10, 50), (20, 100), (30, 150), (50, 200)]

    wf1 = backtest.executar_walk_forward(
        precos, rf, datas_sp, ancora, inicio_oos, fim, cfg, anos_treino=3, pares=pares_sub
    )
    wf2 = backtest.executar_walk_forward(
        precos_mod, rf, datas_sp, ancora, inicio_oos, fim, cfg, anos_treino=3, pares=pares_sub
    )

    # Todas as janelas cujo treino termina <= corte devem escolher o MESMO par exato!
    j1 = wf1["janelas"][wf1["janelas"]["treino_fim"] <= corte]
    j2 = wf2["janelas"][wf2["janelas"]["treino_fim"] <= corte]
    assert len(j1) >= 2
    pd.testing.assert_frame_equal(j1, j2)

    # Todos os retornos, pesos, estados e trades até `corte` devem ser bit-a-bit idênticos!
    d1 = wf1["diario"].loc[:corte]
    d2 = wf2["diario"].loc[:corte]
    pd.testing.assert_frame_equal(d1, d2)

    t1 = wf1["trades"][wf1["trades"]["data_execucao"] <= corte].reset_index(drop=True)
    t2 = wf2["trades"][wf2["trades"]["data_execucao"] <= corte].reset_index(drop=True)
    pd.testing.assert_frame_equal(t1, t2)


def test_desempate_exato_tudo_em_caixa():
    """Quando todos os pares ficam 100% em caixa (Sharpe=0), vence maior MMl e depois MMc."""
    idx = pd.date_range("2015-01-01", periods=1500, freq="D")
    precos = pd.Series(100.0, index=idx)  # constante -> nunca dispara entrada
    rf = pd.Series(0.01 / 365.0, index=idx)
    datas_sp = idx[idx.day_of_week < 5]
    cfg = backtest.ConfigBacktest()

    par, sr, tab = backtest.selecionar_melhor_par(
        precos=precos,
        rf_diario=rf,
        datas_sp500=datas_sp,
        inicio_treino=idx[250],
        fim_treino=idx[1200],
        config_base=cfg,
        data_ancora=idx[250],
    )
    assert sr == 0.0
    assert (tab["sharpe_treino"] == 0.0).all()
    assert par == (50, 200)


def test_ensemble_netting_reduz_custo_e_guard_kelly():
    precos, rf, _ = _serie_sintetica(n=1000, seed=42)
    ancora = dados.data_inicial_indicadores(precos, mml_max=200, lag_direcao=3)
    pares_sub = [(5, 20), (10, 50), (30, 150)]
    cfg = backtest.ConfigBacktest(custo_one_way=0.0015)

    df_ens, _ = backtest.executar_ensemble(
        precos, rf, ancora, ancora, precos.index[-1], cfg, pares=pares_sub
    )
    custos_ind = []
    for mmc, mml in pares_sub:
        df_i, _ = backtest.simular_par(
            precos, rf, backtest.ConfigBacktest(mmc=mmc, mml=mml, custo_one_way=0.0015), ancora, precos.index[-1], ancora
        )
        custos_ind.append(df_i["custo"].sum())
    # Custo do ensemble com netting <= média dos custos individuais
    assert df_ens["custo"].sum() <= np.mean(custos_ind) + 1e-12

    with pytest.raises(ValueError, match="kelly|vt"):
        backtest.executar_ensemble(
            precos, rf, ancora, ancora, precos.index[-1],
            backtest.ConfigBacktest(metodo_tamanho="kelly"),
            pares=pares_sub,
        )


def test_variantes_secundarias_rodam_sem_erro():
    precos, rf, datas_sp = _serie_sintetica(n=1800, seed=99)
    ancora = dados.data_inicial_indicadores(precos, mml_max=200, lag_direcao=3)
    fim = precos.index[-1]
    pares_sub = [(5, 20), (10, 50)]

    # Persistente 3d + lag 2 + Kelly
    df_p3, _ = backtest.simular_par(
        precos, rf, backtest.ConfigBacktest(mmc=5, mml=20, persistente_3d=True), ancora, fim, ancora
    )
    assert len(df_p3) == len(precos.loc[ancora:fim])

    df_k, _ = backtest.simular_par(
        precos, rf, backtest.ConfigBacktest(mmc=5, mml=20, metodo_tamanho="kelly", lambda_kelly=0.25),
        ancora + pd.Timedelta(days=200), fim, ancora,
    )
    assert np.all((df_k["peso_fim"] >= 0.0) & (df_k["peso_fim"] <= 1.0))

    # Benchmark VT sem sinal
    df_vt, _ = backtest.simular_btc_vt_sem_sinal(precos, rf, ancora, ancora, fim)
    assert (df_vt["estado"].iloc[2:] == 1).all()

    # Corte fixo
    cf = backtest.executar_corte_fixo(
        precos, rf, datas_sp, ancora, ancora + pd.DateOffset(years=2),
        ancora + pd.DateOffset(years=2) + pd.Timedelta(days=1), fim,
        backtest.ConfigBacktest(), pares=pares_sub,
    )
    assert cf["par"] in pares_sub

    # Altcoin com agenda do BTC
    janelas = pd.DataFrame([
        {"oos_inicio": ancora + pd.DateOffset(years=2), "oos_fim": fim, "mmc": 5, "mml": 20}
    ])
    df_alt, _ = backtest.executar_altcoin_com_agenda(
        precos, rf, janelas, ancora, ancora + pd.DateOffset(years=2),
        ancora + pd.DateOffset(years=2) + pd.Timedelta(days=30), fim,
        backtest.ConfigBacktest(),
    )
    assert df_alt.index[0] == ancora + pd.DateOffset(years=2) + pd.Timedelta(days=30)


def test_heranca_de_estado_na_troca_de_janela_e_ciclo_continuo():
    """Novo par herda estado comprado/peso real e sinal misto/zero mantém posição."""
    datas = pd.date_range("2020-01-01", periods=15, freq="D")
    rets = np.zeros(15)
    rf = np.zeros(15)
    cfg = backtest.ConfigBacktest(intervalo_decisao=3, offset_ciclo=0, custo_one_way=0.0015, metodo_tamanho="fixo")

    # Par A entra em comprado (sinal +1) até dia 5; Par B assume no dia 6 com sinal 0 (misto)!
    par_a, par_b = (5, 20), (10, 50)
    agenda = {i: (par_a if i < 6 else par_b) for i in range(15)}
    sig_a = np.full(15, 1.0)
    sig_b = np.full(15, 0.0)  # misto -> deve HERDAR comprado do par A!
    sig_b[12] = -1.0  # só sai na decisão de idx=12 (ciclo 0,3,6,9,12) -> exec idx=13

    df, trades = backtest._rodar_loop_execucao(
        datas=datas,
        rets_arr=rets,
        rf_arr=rf,
        decisoes_peso=None,
        agenda_pares=agenda,
        sinais_por_par={par_a: sig_a, par_b: sig_b},
        investido_100_por_par=None,
        pesos_vt_arr=np.ones(15),
        cfg=cfg,
        data_ancora=datas[0],
        inicio=datas[0],
        fim=datas[-1],
    )

    # Entrou em idx=0 -> exec idx=1, manteve comprado durante dias 6..12 (sinal 0 do par B!),
    # saiu em idx=12 -> exec idx=13.
    assert df.loc[datas[1], "estado"] == 1
    assert (df.loc[datas[6]:datas[12], "estado"] == 1).all()
    assert df.loc[datas[13], "estado"] == 0
    assert int(trades["troca_estado"].sum()) == 2
    assert list(trades[trades["troca_estado"]]["data_execucao"]) == [datas[1], datas[13]]
    assert trades.iloc[0]["par"] == "5/20"
    assert trades.iloc[-1]["par"] == "10/50"

