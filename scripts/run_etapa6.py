"""Etapa 6: Análises secundárias ceteris paribus, 30 pares fixos, altcoins e exploratórios."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import (
    ConfigBacktest,
    executar_altcoin_com_agenda,
    executar_corte_fixo,
    executar_ensemble,
    executar_walk_forward,
    simular_btc_vt_sem_sinal,
    simular_par,
)
from src.dados import carregar_serie, compor_no_calendario, converter_dtb3_diario, data_inicial_indicadores
from src.metricas import calcular_metricas_completas, sharpe
from src.sinais import gerar_grade_pares

INICIO_TREINO = pd.Timestamp("2015-04-07")
INICIO_OOS = pd.Timestamp("2018-04-07")
FIM_TREINO_FIXO = pd.Timestamp("2020-04-06")
INICIO_OOS_FIXO = pd.Timestamp("2020-04-07")
DATA_FIM = pd.Timestamp("2026-12-28")

OUT_E5 = Path("outputs/etapa5")
OUT_DIR = Path("outputs/etapa6")
REGISTRO_PATH = Path("registro_de_testes.csv")


def _avaliar_criterio_pt_mesmo_periodo(
    nome: str,
    m_var: dict,
    df_var: pd.DataFrame,
    btc: pd.Series,
    sp500: pd.Series,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
    custo: float = 0.0015,
) -> dict:
    ini = df_var.index[0]
    fim = df_var.index[-1]
    datas_sub = datas_sp500[(datas_sp500 >= ini) & (datas_sp500 <= fim)]
    rf_sp = compor_no_calendario(rf_diario, datas_sub)

    rets_btc = btc.pct_change().fillna(0.0).loc[ini:fim]
    r_btc_sp = compor_no_calendario(rets_btc, datas_sub)
    sr_btc = sharpe(r_btc_sp, rf_sp)

    r_sp500 = sp500.reindex(datas_sub).pct_change().iloc[1:]
    sr_sp500 = sharpe(r_sp500, rf_sp)

    df_vt, _ = simular_btc_vt_sem_sinal(
        precos=btc,
        rf_diario=rf_diario,
        inicio=ini,
        data_ancora=INICIO_TREINO,
        fim=fim,
        vol_alvo=0.40,
        custo_one_way=custo,
    )
    r_vt_sp = compor_no_calendario(df_vt["ret_liq"], datas_sub)
    sr_vt = sharpe(r_vt_sp, rf_sp)

    supera = bool(
        m_var["sharpe_liq"] > sr_btc
        and m_var["sharpe_liq"] > sr_sp500
        and m_var["sharpe_liq"] > sr_vt
    )
    return {
        "nome": nome,
        "inicio": ini.strftime("%Y-%m-%d"),
        "fim": fim.strftime("%Y-%m-%d"),
        "sharpe_modelo": m_var["sharpe_liq"],
        "sharpe_btc_bh": sr_btc,
        "sharpe_sp500": sr_sp500,
        "sharpe_btc_vt40": sr_vt,
        "diff_vs_vt40": m_var["sharpe_liq"] - sr_vt,
        "supera_todos_3": supera,
    }


def _metricas_subperiodo(
    df_wf: pd.DataFrame,
    df_btc: pd.Series,
    df_vt: pd.Series,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
    nome: str,
    ini: pd.Timestamp,
    fim: pd.Timestamp,
) -> dict:
    sub_wf = df_wf.loc[ini:fim]
    datas_sub = datas_sp500[(datas_sp500 >= sub_wf.index[0]) & (datas_sp500 <= sub_wf.index[-1])]
    rf_sp = compor_no_calendario(rf_diario, datas_sub)
    r_wf = compor_no_calendario(sub_wf["ret_liq"], datas_sub)
    r_btc = compor_no_calendario(df_btc.loc[ini:fim], datas_sub)
    r_vt = compor_no_calendario(df_vt.loc[ini:fim], datas_sub)
    return {
        "regime": nome,
        "inicio": datas_sub[0].strftime("%Y-%m-%d"),
        "fim": datas_sub[-1].strftime("%Y-%m-%d"),
        "n_pregoes": int(len(datas_sub) - 1),
        "ret_wf_liq": float((1.0 + r_wf).prod() - 1.0),
        "ret_btc_bh": float((1.0 + r_btc).prod() - 1.0),
        "ret_btc_vt40": float((1.0 + r_vt).prod() - 1.0),
        "sharpe_wf_liq": sharpe(r_wf, rf_sp),
        "sharpe_btc_bh": sharpe(r_btc, rf_sp),
        "sharpe_btc_vt40": sharpe(r_vt, rf_sp),
        "exp_media_wf": float(sub_wf["peso_inicio"].mean()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    btc = carregar_serie("BTC-USD")["Close"].loc[:DATA_FIM]
    sp500 = carregar_serie("^SP500TR")["Close"].loc[:DATA_FIM]
    dtb3 = carregar_serie("DTB3")
    rf_diario = converter_dtb3_diario(dtb3, btc.index)
    datas_sp500 = sp500.index[sp500.index <= DATA_FIM]

    # Carrega principal da Etapa 5
    df_wf_princ = pd.read_csv(OUT_E5 / "wf_principal_diario.csv", parse_dates=["Date"], index_col="Date")
    df_janelas_btc = pd.read_csv(
        OUT_E5 / "wf_principal_janelas.csv",
        parse_dates=["treino_inicio", "treino_fim", "oos_inicio", "oos_fim"],
    )
    df_bench_e5 = pd.read_csv(OUT_E5 / "benchmarks_diario.csv", parse_dates=["Date"], index_col="Date")
    df_met_e5 = pd.read_csv(OUT_E5 / "metricas_etapa5.csv")

    cfg_base = ConfigBacktest(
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

    registro: list[dict] = []
    # Inclui principal no registro
    m_princ = df_met_e5.loc[df_met_e5["nome"] == "WF_Principal_VT40_015"].iloc[0].to_dict()
    registro.append({**m_princ, "categoria": "principal", "concorre_paper_trading": True})

    series_var: dict[str, pd.Series] = {"WF_Principal_VT40_015": df_wf_princ["ret_liq"]}
    elegiveis_pt: list[dict] = [
        _avaliar_criterio_pt_mesmo_periodo(
            "WF_Principal_VT40_015", m_princ, df_wf_princ, btc, sp500, rf_diario, datas_sp500
        )
    ]

    def _registrar_wf(nome: str, cfg: ConfigBacktest, categoria: str, concorre_pt: bool) -> dict:
        res = executar_walk_forward(
            precos=btc,
            rf_diario=rf_diario,
            datas_sp500=datas_sp500,
            inicio_treino_inicial=INICIO_TREINO,
            data_inicio_oos=INICIO_OOS,
            data_fim=DATA_FIM,
            config_base=cfg,
            anos_treino=3,
        )
        m = calcular_metricas_completas(res["diario"], res["trades"], rf_diario, datas_sp500, nome=nome)
        registro.append({**m, "categoria": categoria, "concorre_paper_trading": concorre_pt})
        series_var[nome] = res["diario"]["ret_liq"]
        if concorre_pt:
            elegiveis_pt.append(
                _avaliar_criterio_pt_mesmo_periodo(
                    nome, m, res["diario"], btc, sp500, rf_diario, datas_sp500
                )
            )
        return res

    # --- 1. Análises secundárias ceteris paribus ---
    cf = executar_corte_fixo(
        precos=btc,
        rf_diario=rf_diario,
        datas_sp500=datas_sp500,
        inicio_treino=INICIO_TREINO,
        fim_treino=FIM_TREINO_FIXO,
        data_inicio_oos=INICIO_OOS_FIXO,
        data_fim=DATA_FIM,
        config_base=cfg_base,
    )
    m_cf = calcular_metricas_completas(cf["diario"], cf["trades"], rf_diario, datas_sp500, nome="WF_CorteFixo_VT40_015")
    registro.append({**m_cf, "categoria": "secundaria", "concorre_paper_trading": True})
    series_var["WF_CorteFixo_VT40_015"] = cf["diario"]["ret_liq"]
    elegiveis_pt.append(
        _avaliar_criterio_pt_mesmo_periodo(
            "WF_CorteFixo_VT40_015", m_cf, cf["diario"], btc, sp500, rf_diario, datas_sp500
        )
    )

    _registrar_wf("WF_CruzamentoPuro_VT40_015", replace(cfg_base, com_direcao=False), "secundaria", True)
    _registrar_wf("WF_Persistente3d_VT40_015", replace(cfg_base, persistente_3d=True), "secundaria", True)
    _registrar_wf("WF_Ciclo_Offset1_VT40_015", replace(cfg_base, offset_ciclo=1), "secundaria", False)
    _registrar_wf("WF_Ciclo_Offset2_VT40_015", replace(cfg_base, offset_ciclo=2), "secundaria", False)
    _registrar_wf("WF_Fixo100_015", replace(cfg_base, metodo_tamanho="fixo"), "secundaria", True)
    _registrar_wf("WF_Kelly025_015", replace(cfg_base, metodo_tamanho="kelly", lambda_kelly=0.25), "secundaria", True)
    _registrar_wf("WF_Kelly050_015", replace(cfg_base, metodo_tamanho="kelly", lambda_kelly=0.50), "secundaria", True)
    _registrar_wf("WF_Custo0_VT40", replace(cfg_base, custo_one_way=0.0), "secundaria_custo", False)
    _registrar_wf("WF_Custo050_VT40", replace(cfg_base, custo_one_way=0.0050), "secundaria_custo", True)
    _registrar_wf("WF_EMA_VT40_015", replace(cfg_base, tipo_media="ema"), "secundaria", True)

    df_ens, tr_ens = executar_ensemble(
        precos=btc,
        rf_diario=rf_diario,
        data_ancora=INICIO_TREINO,
        data_inicio_oos=INICIO_OOS,
        data_fim=DATA_FIM,
        config_base=cfg_base,
    )
    m_ens = calcular_metricas_completas(df_ens, tr_ens, rf_diario, datas_sp500, nome="Ensemble_30Pares_VT40_015")
    registro.append({**m_ens, "categoria": "secundaria", "concorre_paper_trading": True})
    series_var["Ensemble_30Pares_VT40_015"] = df_ens["ret_liq"]
    elegiveis_pt.append(
        _avaliar_criterio_pt_mesmo_periodo(
            "Ensemble_30Pares_VT40_015", m_ens, df_ens, btc, sp500, rf_diario, datas_sp500
        )
    )

    # --- 2. Validação externa em altcoins (sem reotimizar) ---
    for ticker in ("ETH-USD", "XRP-USD", "LTC-USD"):
        alt = carregar_serie(ticker)["Close"].loc[:DATA_FIM]
        rf_alt = converter_dtb3_diario(dtb3, alt.index)
        prim_ind = data_inicial_indicadores(alt, mml_max=200, lag_direcao=3)
        df_alt, tr_alt = executar_altcoin_com_agenda(
            precos_alt=alt,
            rf_diario=rf_alt,
            janelas_btc=df_janelas_btc,
            data_ancora=INICIO_TREINO,
            inicio_oos_btc=INICIO_OOS,
            primeira_data_ind_alt=prim_ind,
            data_fim=DATA_FIM,
            config_base=cfg_base,
        )
        nome_alt = f"ALT_{ticker.replace('-', '_')}_015"
        m_alt = calcular_metricas_completas(df_alt, tr_alt, rf_alt, datas_sp500, nome=nome_alt)
        registro.append({**m_alt, "categoria": "altcoin", "concorre_paper_trading": False})
        series_var[nome_alt] = df_alt["ret_liq"]

    # --- 3. Grade dos 30 pares fixos (OOS e período completo) ---
    pares = gerar_grade_pares()
    pares_oos_map: dict[str, pd.Series] = {}
    pares_full_map: dict[str, pd.Series] = {}
    for mmc, mml in pares:
        cfg_p = replace(cfg_base, mmc=mmc, mml=mml)
        chave = f"Par_{mmc}_{mml}"

        df_p_oos, tr_p_oos = simular_par(
            btc, rf_diario, cfg_p, inicio=INICIO_OOS, fim=DATA_FIM, data_ancora=INICIO_TREINO
        )
        m_p_oos = calcular_metricas_completas(
            df_p_oos, tr_p_oos, rf_diario, datas_sp500, nome=f"{chave}_OOS"
        )
        registro.append({**m_p_oos, "categoria": "par_fixo_oos", "concorre_paper_trading": False})
        pares_oos_map[chave] = df_p_oos["ret_liq"]

        df_p_full, tr_p_full = simular_par(
            btc, rf_diario, cfg_p, inicio=INICIO_TREINO, fim=DATA_FIM, data_ancora=INICIO_TREINO
        )
        m_p_full = calcular_metricas_completas(
            df_p_full, tr_p_full, rf_diario, datas_sp500, nome=f"{chave}_FULL"
        )
        registro.append({**m_p_full, "categoria": "par_fixo_full", "concorre_paper_trading": False})
        pares_full_map[chave] = df_p_full["ret_liq"]

    # --- 4. Extensões Pesquisa Estendida (EXPLORATORIO) ---
    for vol_t in (0.20, 0.30, 0.50, 0.60):
        nome_v = f"EXP_VolTarget_{int(vol_t * 100)}_015"
        _registrar_wf(nome_v, replace(cfg_base, vol_alvo=vol_t), "exploratorio", False)

    _registrar_wf("EXP_LagExecucao2_VT40_015", replace(cfg_base, lag_execucao=2), "exploratorio", False)

    regimes = [
        _metricas_subperiodo(df_wf_princ, df_bench_e5["btc_bh_ret"], df_bench_e5["btc_vt40_ret_liq"], rf_diario, datas_sp500, "2018*_Bear", pd.Timestamp("2018-04-07"), pd.Timestamp("2018-12-31")),
        _metricas_subperiodo(df_wf_princ, df_bench_e5["btc_bh_ret"], df_bench_e5["btc_vt40_ret_liq"], rf_diario, datas_sp500, "2019-2021_Bull", pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")),
        _metricas_subperiodo(df_wf_princ, df_bench_e5["btc_bh_ret"], df_bench_e5["btc_vt40_ret_liq"], rf_diario, datas_sp500, "2022_Bear", pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")),
        _metricas_subperiodo(df_wf_princ, df_bench_e5["btc_bh_ret"], df_bench_e5["btc_vt40_ret_liq"], rf_diario, datas_sp500, "2023-2026*_Recup", pd.Timestamp("2023-01-01"), DATA_FIM),
    ]

    # Salva todos os arquivos
    df_registro = pd.DataFrame(registro)
    df_registro.to_csv(REGISTRO_PATH, index=False)

    pd.DataFrame(series_var).to_csv(OUT_DIR / "series_variantes_diario.csv", date_format="%Y-%m-%d")
    pd.DataFrame(pares_oos_map).to_csv(OUT_DIR / "pares_30_oos_diario.csv", date_format="%Y-%m-%d")
    pd.DataFrame(pares_full_map).to_csv(OUT_DIR / "pares_30_completo_diario.csv", date_format="%Y-%m-%d")
    pd.DataFrame(elegiveis_pt).to_csv(OUT_DIR / "criterio_paper_trading.csv", index=False)
    pd.DataFrame(regimes).to_csv(OUT_DIR / "regimes_exploratorio.csv", index=False)

    resumo = {
        "n_total_registros": int(len(df_registro)),
        "corte_fixo_par_escolhido": list(cf["par"]),
        "corte_fixo_sharpe_treino": float(cf["sharpe_treino"]),
        "algum_modelo_supera_3_benchmarks": bool(any(x["supera_todos_3"] for x in elegiveis_pt)),
        "modelos_que_superam_3_benchmarks": [x for x in elegiveis_pt if x["supera_todos_3"]],
    }
    (OUT_DIR / "resumo_etapa6.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Impressão concisa para auditoria
    cols = ["nome", "categoria", "cagr_liq", "vol_anual", "max_dd_sp500", "sharpe_liq", "sortino_liq", "n_operacoes", "turnover_anual", "arrasto_custos_cagr"]
    print("=== VARIANTES PRINCIPAIS, SECUNDÁRIAS, ALTCOINS E EXPLORATÓRIOS ===")
    mask_show = ~df_registro["categoria"].isin(["par_fixo_oos", "par_fixo_full"])
    print(df_registro.loc[mask_show, cols].to_string(index=False))

    print("\n=== REGIMES / SUBPERÍODOS (EXPLORATÓRIO) ===")
    print(pd.DataFrame(regimes).to_string(index=False))

    print("\n=== CRITÉRIO PAPER TRADING (MESMO PERÍODO) ===")
    print(pd.DataFrame(elegiveis_pt)[["nome", "sharpe_modelo", "sharpe_btc_bh", "sharpe_sp500", "sharpe_btc_vt40", "diff_vs_vt40", "supera_todos_3"]].to_string(index=False))
    print(f"\nTotal de execuções registradas em registro_de_testes.csv: {len(df_registro)}")
    print(f"Corte fixo par escolhido (2015-2020): {cf['par']} (Sharpe treino={cf['sharpe_treino']:.3f})")


if __name__ == "__main__":
    main()
