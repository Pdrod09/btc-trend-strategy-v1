"""Testes do script paper_trading.py: paridade com backtest, idempotência e reotimização."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from paper_trading import paper_trading as pt
from src.backtest import ConfigBacktest, executar_walk_forward
from src.dados import carregar_serie, converter_dtb3_diario


def _cfg_teste(data_base: str, mmc: int, mml: int, ultima_reot: str) -> dict:
    return {
        "modelo": {
            "nome": "WF_CruzamentoPuro_VT40_015",
            "classificacao": "EXPLORATORIA",
            "ticker": "BTC-USD",
            "benchmark_sp500": "^SP500TR",
            "taxa_livre_risco": "DTB3",
        },
        "parametros": {
            "mmc_inicial": mmc,
            "mml_inicial": mml,
            "tipo_media": "sma",
            "com_direcao": False,
            "persistente_3d": False,
            "intervalo_decisao": 3,
            "data_ancora_ciclo": "2015-04-07",
            "offset_ciclo": 0,
            "lag_execucao": 1,
            "metodo_tamanho": "vt",
            "vol_alvo": 0.40,
            "janela_vol": 30,
            "custo_one_way": 0.0015,
        },
        "walk_forward": {
            "anos_treino": 3,
            "mes_reotimizacao": 4,
            "dia_reotimizacao": 7,
            "ultima_reotimizacao": ultima_reot,
            "proxima_reotimizacao": "2027-04-07",
            "sharpe_treino_ultimo_par": 0.0,
        },
        "estado_inicial": {
            "data_base": data_base,
            "estado_decisao": 0,
            "estado_execucao": 0,
            "peso_atual": 0.0,
            "capital_virtual_inicial": 100000.0,
            "ordem_pendente": None,
        },
    }


def test_paper_trading_reproduz_decisoes_e_custos_do_backtest():
    """Compara o paper trading dia a dia contra o backtest real de 2025-04-07 a 2025-09-30."""
    btc = carregar_serie("BTC-USD")["Close"].loc[:"2025-09-30"]
    sp500 = carregar_serie("^SP500TR")["Close"].loc[:"2025-09-30"]
    rf = converter_dtb3_diario(carregar_serie("DTB3"), btc.index)

    cfg_bt = ConfigBacktest(
        tipo_media="sma",
        com_direcao=False,
        persistente_3d=False,
        intervalo_decisao=3,
        offset_ciclo=0,
        metodo_tamanho="vt",
        vol_alvo=0.40,
        custo_one_way=0.0015,
        lag_execucao=1,
    )
    wf = executar_walk_forward(
        precos=btc,
        rf_diario=rf,
        datas_sp500=sp500.index,
        inicio_treino_inicial=pd.Timestamp("2015-04-07"),
        data_inicio_oos=pd.Timestamp("2025-04-07"),
        data_fim=pd.Timestamp("2025-09-30"),
        config_base=cfg_bt,
        anos_treino=3,
    )
    df_bt = wf["diario"]
    tr_bt = wf["trades"]

    # Inicializa paper trading na véspera (2025-04-06) para que 2025-04-07 dispare reotimização real.
    cfg_y = _cfg_teste("2025-04-06", mmc=5, mml=100, ultima_reot="2024-04-07")
    est_ini = pt.estado_inicial_de_config(cfg_y)
    est_fim, df_pt, tr_pt = pt.processar_dias_fechados(
        precos=btc,
        rf_diario=rf,
        datas_sp500=sp500.index,
        cfg_yaml=cfg_y,
        estado=est_ini,
        agora_utc=pd.Timestamp("2025-10-01 02:00:00+00:00"),
        reotimizar=True,
    )

    assert est_fim["ultima_reotimizacao"] == "2025-04-07"
    assert est_fim["mmc"] == int(df_bt["mmc_ativo"].iloc[-1])
    assert est_fim["mml"] == int(df_bt["mml_ativo"].iloc[-1])
    assert len(df_pt) == len(df_bt)
    assert np.allclose(df_pt["ret_bruto"].to_numpy(), df_bt["ret_bruto"].to_numpy(), atol=1e-12)
    assert np.allclose(df_pt["ret_liq"].to_numpy(), df_bt["ret_liq"].to_numpy(), atol=1e-12)
    assert np.allclose(df_pt["peso_fim"].to_numpy(), df_bt["peso_fim"].to_numpy(), atol=1e-12)
    assert np.allclose(df_pt["custo"].to_numpy(), df_bt["custo"].to_numpy(), atol=1e-12)
    assert len(tr_pt) == len(tr_bt)
    assert np.allclose(tr_pt["delta_w"].to_numpy(), tr_bt["delta_w"].to_numpy(), atol=1e-12)


def test_idempotencia_dias_perdidos_e_candle_utc_aberto():
    btc = carregar_serie("BTC-USD")["Close"].loc[:"2025-05-20"]
    sp500 = carregar_serie("^SP500TR")["Close"].loc[:"2025-05-20"]
    rf = converter_dtb3_diario(carregar_serie("DTB3"), btc.index)

    cfg_y = _cfg_teste("2025-04-06", mmc=5, mml=100, ultima_reot="2024-04-07")
    est0 = pt.estado_inicial_de_config(cfg_y)

    # 1. Rodar 2x no mesmo dia (ignora candle aberto de 2025-05-20 porque agora é 2025-05-20 12:00 UTC)
    est1, df1, ord1 = pt.processar_dias_fechados(
        btc, rf, sp500.index, cfg_y, est0, agora_utc=pd.Timestamp("2025-05-20 12:00:00+00:00")
    )
    assert est1["ultima_data_processada"] == "2025-05-19"  # ignorou dia 20 aberto!
    assert est1["ultima_reotimizacao"] == "2025-04-07"

    est2, df2, ord2 = pt.processar_dias_fechados(
        btc, rf, sp500.index, cfg_y, est1, agora_utc=pd.Timestamp("2025-05-20 18:00:00+00:00")
    )
    assert est2 == est1
    assert df2.empty and ord2.empty  # zero ordens duplicadas!

    # 2. Comparar execução em bloco (dias perdidos) vs. execução diária
    est_step = pt.estado_inicial_de_config(cfg_y)
    for d in pd.date_range("2025-04-07", "2025-05-19", freq="D"):
        est_step, _, _ = pt.processar_dias_fechados(
            btc.loc[:d], rf.loc[:d], sp500.index, cfg_y, est_step, agora_utc=d + pd.Timedelta(days=1, hours=2)
        )
    assert est_step["ultima_reotimizacao"] == est1["ultima_reotimizacao"]
    assert est_step["mmc"] == est1["mmc"] and est_step["mml"] == est1["mml"]
    assert np.isclose(est_step["capital_virtual"], est1["capital_virtual"], atol=1e-10)
    assert np.isclose(est_step["peso_atual"], est1["peso_atual"], atol=1e-12)


def test_reotimizacao_nao_repete_apos_dia_perdido():
    assert pt.precisa_reotimizar(pd.Timestamp("2027-04-12"), pd.Timestamp("2026-04-07"), 4, 7) is True
    assert pt.precisa_reotimizar(pd.Timestamp("2027-04-13"), pd.Timestamp("2027-04-12"), 4, 7) is False
    assert pt.precisa_reotimizar(pd.Timestamp("2027-04-06"), pd.Timestamp("2026-04-07"), 4, 7) is False
