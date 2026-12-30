"""Etapa 5: Executa o walk-forward principal e os 4 benchmarks no OOS."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import (
    ConfigBacktest,
    executar_walk_forward,
    simular_btc_vt_sem_sinal,
)
from src.dados import carregar_serie, compor_no_calendario, converter_dtb3_diario
from src.metricas import (
    DIAS_ANO_CAGR,
    alinhar_para_sp500,
    cagr,
    calcular_metricas_completas,
    calmar,
    max_drawdown,
    retornos_anuais,
    sharpe,
    sharpe_por_pregao,
    sortino,
    volatilidade_anualizada,
)

INICIO_TREINO = pd.Timestamp("2015-04-07")
INICIO_OOS = pd.Timestamp("2018-04-07")
DATA_FIM = pd.Timestamp("2026-12-28")
OUT_DIR = Path("outputs/etapa5")


def _df_buy_and_hold(retornos: pd.Series, inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.DataFrame:
    r = retornos.loc[inicio:fim].copy()
    return pd.DataFrame(
        {
            "ret_bruto": r,
            "ret_liq": r,
            "peso_inicio": 1.0,
            "peso_fim": 1.0,
            "estado": 1,
            "turnover": 0.0,
            "custo": 0.0,
        },
        index=r.index,
    )


def _metricas_sp500_bh(
    precos_sp: pd.Series,
    rf_diario: pd.Series,
    datas_oos_sp: pd.DatetimeIndex,
    nome: str,
) -> dict:
    r_sp = precos_sp.reindex(datas_oos_sp).pct_change().iloc[1:]
    rf_sp = compor_no_calendario(rf_diario, datas_oos_sp)
    n_dias = int((datas_oos_sp[-1] - datas_oos_sp[0]).days)
    cagr_val = cagr(r_sp, n_dias)
    mdd = max_drawdown(r_sp)
    return {
        "nome": nome,
        "inicio": datas_oos_sp[0].strftime("%Y-%m-%d"),
        "fim": datas_oos_sp[-1].strftime("%Y-%m-%d"),
        "n_pregoes": int(len(r_sp)),
        "anos_corridos": round(n_dias / DIAS_ANO_CAGR, 3),
        "retorno_total_liq": float((1.0 + r_sp).prod() - 1.0),
        "cagr_liq": cagr_val,
        "cagr_bruto": cagr_val,
        "vol_anual": volatilidade_anualizada(r_sp),
        "max_dd_sp500": mdd,
        "max_dd_diario": mdd,
        "sharpe_liq": sharpe(r_sp, rf_sp),
        "sharpe_bruto": sharpe(r_sp, rf_sp),
        "sharpe_por_pregao": sharpe_por_pregao(r_sp, rf_sp),
        "sortino_liq": sortino(r_sp, rf_sp),
        "calmar_liq": calmar(cagr_val, mdd),
        "n_operacoes": 0,
        "turnover_anual": 0.0,
        "arrasto_custos_cagr": 0.0,
        "custo_total_anualizado": 0.0,
        "tempo_investido": 1.0,
        "exposicao_media": 1.0,
    }


def _metricas_peso_constante_sp500(
    ret_btc_sp: pd.Series,
    rf_sp: pd.Series,
    datas_oos_sp: pd.DatetimeIndex,
    peso: float,
    nome: str,
) -> tuple[dict, dict]:
    """Calcula BTC com peso constante rebalanceado nos pregões S&P 500 + nota de drift."""
    r_const = peso * ret_btc_sp + (1.0 - peso) * rf_sp
    n_dias = int((datas_oos_sp[-1] - datas_oos_sp[0]).days)
    cagr_val = cagr(r_const, n_dias)
    mdd = max_drawdown(r_const)

    # Nota de drift: carteira buy-and-hold iniciando com `peso` em BTC e (1-peso) em DTB3.
    fator_btc = (1.0 + ret_btc_sp).cumprod()
    fator_rf = (1.0 + rf_sp).cumprod()
    eq_drift = peso * fator_btc + (1.0 - peso) * fator_rf
    r_drift = pd.concat([pd.Series([1.0], index=[datas_oos_sp[0]]), eq_drift]).pct_change().iloc[1:]
    cagr_drift = cagr(r_drift, n_dias)
    mdd_drift = max_drawdown(r_drift)
    peso_final_drift = float((peso * fator_btc.iloc[-1]) / eq_drift.iloc[-1])

    metricas = {
        "nome": nome,
        "inicio": datas_oos_sp[0].strftime("%Y-%m-%d"),
        "fim": datas_oos_sp[-1].strftime("%Y-%m-%d"),
        "n_pregoes": int(len(r_const)),
        "anos_corridos": round(n_dias / DIAS_ANO_CAGR, 3),
        "retorno_total_liq": float((1.0 + r_const).prod() - 1.0),
        "cagr_liq": cagr_val,
        "cagr_bruto": cagr_val,
        "vol_anual": volatilidade_anualizada(r_const),
        "max_dd_sp500": mdd,
        "max_dd_diario": np.nan,
        "sharpe_liq": sharpe(r_const, rf_sp),
        "sharpe_bruto": sharpe(r_const, rf_sp),
        "sharpe_por_pregao": sharpe_por_pregao(r_const, rf_sp),
        "sortino_liq": sortino(r_const, rf_sp),
        "calmar_liq": calmar(cagr_val, mdd),
        "n_operacoes": 0,
        "turnover_anual": 0.0,
        "arrasto_custos_cagr": 0.0,
        "custo_total_anualizado": 0.0,
        "tempo_investido": 1.0 if peso > 0 else 0.0,
        "exposicao_media": peso,
    }
    nota_drift = {
        "peso_inicial_constante": peso,
        "peso_final_com_drift": peso_final_drift,
        "cagr_drift_bh": cagr_drift,
        "max_dd_drift_bh": mdd_drift,
        "sharpe_drift_bh": sharpe(r_drift, rf_sp),
    }
    return metricas, nota_drift


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    btc = carregar_serie("BTC-USD")["Close"].loc[:DATA_FIM]
    sp500 = carregar_serie("^SP500TR")["Close"].loc[:DATA_FIM]
    dtb3 = carregar_serie("DTB3")
    rf_diario = converter_dtb3_diario(dtb3, btc.index)
    datas_sp500 = sp500.index[sp500.index <= DATA_FIM]

    cfg_principal = ConfigBacktest(
        tipo_media="sma",
        com_direcao=True,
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
        rf_diario=rf_diario,
        datas_sp500=datas_sp500,
        inicio_treino_inicial=INICIO_TREINO,
        data_inicio_oos=INICIO_OOS,
        data_fim=DATA_FIM,
        config_base=cfg_principal,
        anos_treino=3,
    )
    df_wf = wf["diario"]
    df_trades = wf["trades"]
    df_janelas = wf["janelas"]
    df_tab_treino = wf["tabelas_treino"]

    # Benchmarks no mesmo OOS
    rets_btc = btc.pct_change().fillna(0.0)
    df_btc_bh = _df_buy_and_hold(rets_btc, INICIO_OOS, DATA_FIM)
    df_btc_vt, tr_btc_vt = simular_btc_vt_sem_sinal(
        precos=btc,
        rf_diario=rf_diario,
        inicio=INICIO_OOS,
        data_ancora=INICIO_TREINO,
        fim=DATA_FIM,
        vol_alvo=0.40,
        custo_one_way=0.0015,
        intervalo_decisao=3,
        offset_ciclo=0,
    )

    m_wf = calcular_metricas_completas(df_wf, df_trades, rf_diario, datas_sp500, nome="WF_Principal_VT40_015")
    m_btc_bh = calcular_metricas_completas(df_btc_bh, None, rf_diario, datas_sp500, nome="BTC_BuyAndHold")
    m_btc_vt = calcular_metricas_completas(df_btc_vt, tr_btc_vt, rf_diario, datas_sp500, nome="BTC_VT40_SemSinal_015")

    r_btc_sp, _, rf_sp, datas_oos_sp = alinhar_para_sp500(df_btc_bh, rf_diario, datas_sp500)
    m_sp500 = _metricas_sp500_bh(sp500, rf_diario, datas_oos_sp, nome="SP500_TR_BuyAndHold")
    m_exp, nota_drift = _metricas_peso_constante_sp500(
        r_btc_sp, rf_sp, datas_oos_sp, peso=m_wf["exposicao_media"], nome="BTC_ExpMedia_RebalSP500_0"
    )

    df_metricas = pd.DataFrame([m_wf, m_btc_bh, m_btc_vt, m_exp, m_sp500])

    # Salva artefatos
    df_wf.to_csv(OUT_DIR / "wf_principal_diario.csv", date_format="%Y-%m-%d")
    df_trades.to_csv(OUT_DIR / "wf_principal_trades.csv", index=False, date_format="%Y-%m-%d")
    df_janelas.to_csv(OUT_DIR / "wf_principal_janelas.csv", index=False, date_format="%Y-%m-%d")
    df_tab_treino.to_csv(OUT_DIR / "wf_principal_tabelas_treino.csv", index=False, date_format="%Y-%m-%d")
    pd.DataFrame(
        {
            "btc_bh_ret": df_btc_bh["ret_liq"],
            "btc_vt40_ret_liq": df_btc_vt["ret_liq"],
            "btc_vt40_ret_bruto": df_btc_vt["ret_bruto"],
            "btc_vt40_peso_inicio": df_btc_vt["peso_inicio"],
            "rf_diario": rf_diario.reindex(df_wf.index),
        }
    ).to_csv(OUT_DIR / "benchmarks_diario.csv", date_format="%Y-%m-%d")
    df_metricas.to_csv(OUT_DIR / "metricas_etapa5.csv", index=False)

    supera_todos = bool(
        m_wf["sharpe_liq"] > m_btc_bh["sharpe_liq"]
        and m_wf["sharpe_liq"] > m_sp500["sharpe_liq"]
        and m_wf["sharpe_liq"] > m_btc_vt["sharpe_liq"]
    )
    resumo = {
        "janelas": df_janelas.assign(
            treino_inicio=df_janelas["treino_inicio"].dt.strftime("%Y-%m-%d"),
            treino_fim=df_janelas["treino_fim"].dt.strftime("%Y-%m-%d"),
            oos_inicio=df_janelas["oos_inicio"].dt.strftime("%Y-%m-%d"),
            oos_fim=df_janelas["oos_fim"].dt.strftime("%Y-%m-%d"),
        ).to_dict(orient="records"),
        "nota_drift_exp_media": nota_drift,
        "retornos_anuais_wf_liq": retornos_anuais(df_wf["ret_liq"]).round(4).to_dict(),
        "retornos_anuais_btc_bh": retornos_anuais(df_btc_bh["ret_liq"]).round(4).to_dict(),
        "h2_preliminar_mdd_menor_que_exp_media": bool(m_wf["max_dd_sp500"] > m_exp["max_dd_sp500"]),
        "alerta_sharpe_maior_que_2": bool(m_wf["sharpe_liq"] > 2.0),
        "wf_principal_supera_3_benchmarks_criterio_pt": supera_todos,
        "ultimo_estado_wf": {
            "data": df_wf.index[-1].strftime("%Y-%m-%d"),
            "mmc": int(df_wf["mmc_ativo"].iloc[-1]),
            "mml": int(df_wf["mml_ativo"].iloc[-1]),
            "estado": int(df_wf["estado"].iloc[-1]),
            "peso_fim": float(df_wf["peso_fim"].iloc[-1]),
        },
    }
    (OUT_DIR / "resumo_etapa5.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== MÉTRICAS ETAPA 5 (OOS 2018-04-07 a 2026-12-28) ===")
    cols_show = [
        "nome", "cagr_liq", "cagr_bruto", "vol_anual", "max_dd_sp500", "max_dd_diario",
        "sharpe_liq", "sharpe_bruto", "sortino_liq", "calmar_liq",
        "n_operacoes", "turnover_anual", "arrasto_custos_cagr", "tempo_investido", "exposicao_media",
    ]
    print(df_metricas[cols_show].to_string(index=False))
    print("\n=== JANELAS SELECIONADAS (WALK-FORWARD) ===")
    print(df_janelas[["janela", "oos_inicio", "oos_fim", "mmc", "mml", "sharpe_treino"]].to_string(index=False))
    print("\n=== RESUMO ADICIONAL ===")
    print(json.dumps({k: resumo[k] for k in ["nota_drift_exp_media", "h2_preliminar_mdd_menor_que_exp_media", "alerta_sharpe_maior_que_2", "wf_principal_supera_3_benchmarks_criterio_pt", "ultimo_estado_wf"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
