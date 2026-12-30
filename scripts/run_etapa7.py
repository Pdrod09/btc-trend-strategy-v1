"""Etapa 7: Inferência estatística completa (NW 1994, Bootstrap, SPA, DSR e H1–H4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.dados import carregar_serie, compor_no_calendario, converter_dtb3_diario
from src.estatistica import (
    bootstrap_diferenca_sharpe,
    calcular_dsr,
    n_efetivo_correlacao,
    regressao_alfa_newey_west,
    teste_spa_hansen,
)
from src.metricas import sharpe, sharpe_por_pregao

INICIO_TREINO = pd.Timestamp("2015-04-07")
INICIO_OOS = pd.Timestamp("2018-04-07")
DATA_FIM = pd.Timestamp("2026-12-28")

OUT_E5 = Path("outputs/etapa5")
OUT_E6 = Path("outputs/etapa6")
OUT_DIR = Path("outputs/etapa7")


def _validar_nw_statsmodels(r_est: pd.Series, r_btc: pd.Series, rf: pd.Series, res_nosso: dict) -> dict:
    df = pd.concat([r_est.rename("re"), r_btc.rename("rb"), rf.rename("rf")], axis=1).dropna()
    y = df["re"] - df["rf"]
    X = sm.add_constant(df["rb"] - df["rf"])
    # statsmodels usa Bartlett kernel idêntico ao nosso com use_correction=False
    ols_hac = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": res_nosso["lags_nw"], "use_correction": False},
    )
    diff_alfa = abs(float(ols_hac.params.iloc[0]) - res_nosso["alfa_diario"])
    diff_se = abs(float(ols_hac.bse.iloc[0]) - res_nosso["se_alfa"])
    return {
        "alfa_diario_sm": float(ols_hac.params.iloc[0]),
        "se_alfa_sm": float(ols_hac.bse.iloc[0]),
        "diff_alfa": diff_alfa,
        "diff_se": diff_se,
        "ok": bool(diff_alfa < 1e-12 and diff_se < 1e-12),
    }


def _compor_df_para_sp(df_diario: pd.DataFrame, datas_sp: pd.DatetimeIndex) -> pd.DataFrame:
    out = {}
    for col in df_diario.columns:
        s = df_diario[col]
        if s.isna().any():
            continue
        out[col] = compor_no_calendario(s, datas_sp)
    return pd.DataFrame(out)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    btc = carregar_serie("BTC-USD")["Close"].loc[:DATA_FIM]
    sp500 = carregar_serie("^SP500TR")["Close"].loc[:DATA_FIM]
    dtb3 = carregar_serie("DTB3")
    rf_diario = converter_dtb3_diario(dtb3, btc.index)
    datas_sp = sp500.index[sp500.index <= DATA_FIM]

    df_wf = pd.read_csv(OUT_E5 / "wf_principal_diario.csv", parse_dates=["Date"], index_col="Date")
    df_bench = pd.read_csv(OUT_E5 / "benchmarks_diario.csv", parse_dates=["Date"], index_col="Date")
    df_met_e5 = pd.read_csv(OUT_E5 / "metricas_etapa5.csv")
    df_var = pd.read_csv(OUT_E6 / "series_variantes_diario.csv", parse_dates=["Date"], index_col="Date")
    df_p30_oos = pd.read_csv(OUT_E6 / "pares_30_oos_diario.csv", parse_dates=["Date"], index_col="Date")
    df_p30_full = pd.read_csv(OUT_E6 / "pares_30_completo_diario.csv", parse_dates=["Date"], index_col="Date")
    df_reg = pd.read_csv("registro_de_testes.csv")

    datas_oos_sp = datas_sp[(datas_sp >= INICIO_OOS) & (datas_sp <= DATA_FIM)]
    datas_full_sp = datas_sp[(datas_sp >= INICIO_TREINO) & (datas_sp <= DATA_FIM)]

    r_btc_oos_sp = compor_no_calendario(df_bench["btc_bh_ret"], datas_oos_sp)
    r_vt_oos_sp = compor_no_calendario(df_bench["btc_vt40_ret_liq"], datas_oos_sp)
    r_sp500_oos_sp = sp500.reindex(datas_oos_sp).pct_change().iloc[1:]
    rf_oos_sp = compor_no_calendario(rf_diario, datas_oos_sp)

    r_btc_full = btc.pct_change().fillna(0.0).loc[INICIO_TREINO:DATA_FIM]
    r_btc_full_sp = compor_no_calendario(r_btc_full, datas_full_sp)
    rf_full_sp = compor_no_calendario(rf_diario, datas_full_sp)

    # --- 1. H1 e regressões Newey-West (1994) para variantes principais ---
    alvos_nw = [
        "WF_Principal_VT40_015",
        "WF_CruzamentoPuro_VT40_015",
        "Ensemble_30Pares_VT40_015",
        "WF_Persistente3d_VT40_015",
        "WF_Fixo100_015",
        "WF_Kelly025_015",
        "WF_Kelly050_015",
        "WF_Custo0_VT40",
        "WF_Custo050_VT40",
        "WF_EMA_VT40_015",
        "WF_Ciclo_Offset1_VT40_015",
        "WF_Ciclo_Offset2_VT40_015",
    ]
    linhas_nw = []
    validacao_sm = None
    for nome in alvos_nw:
        r_sp = compor_no_calendario(df_var[nome], datas_oos_sp)
        res = regressao_alfa_newey_west(r_sp, r_btc_oos_sp, rf_oos_sp)
        if nome == "WF_Principal_VT40_015":
            validacao_sm = _validar_nw_statsmodels(r_sp, r_btc_oos_sp, rf_oos_sp, res)
        linhas_nw.append({"modelo": nome, **res})
    # Benchmark VT40 sem sinal
    res_vt_nw = regressao_alfa_newey_west(r_vt_oos_sp, r_btc_oos_sp, rf_oos_sp)
    linhas_nw.append({"modelo": "BTC_VT40_SemSinal_015", **res_vt_nw})
    df_nw = pd.DataFrame(linhas_nw)
    df_nw.to_csv(OUT_DIR / "regressao_newey_west_variantes.csv", index=False)

    # --- 2. H3: 30 pares fixos (OOS e período completo) ---
    p30_oos_sp = _compor_df_para_sp(df_p30_oos, datas_oos_sp)
    p30_full_sp = _compor_df_para_sp(df_p30_full, datas_full_sp)

    linhas_h3 = []
    for col in df_p30_oos.columns:
        _, mmc_s, mml_s = col.split("_")
        mmc, mml = int(mmc_s), int(mml_s)
        nw_o = regressao_alfa_newey_west(p30_oos_sp[col], r_btc_oos_sp, rf_oos_sp)
        nw_f = regressao_alfa_newey_west(p30_full_sp[col], r_btc_full_sp, rf_full_sp)
        linhas_h3.append(
            {
                "par": f"{mmc}/{mml}",
                "mmc": mmc,
                "mml": mml,
                "alfa_anual_oos": nw_o["alfa_anualizado"],
                "beta_oos": nw_o["beta"],
                "t_alfa_oos": nw_o["t_alfa"],
                "p_uni_oos": nw_o["p_alfa_unilateral"],
                "lags_nw_oos": nw_o["lags_nw"],
                "sharpe_oos": sharpe(p30_oos_sp[col], rf_oos_sp),
                "alfa_anual_full": nw_f["alfa_anualizado"],
                "p_uni_full": nw_f["p_alfa_unilateral"],
                "sharpe_full": sharpe(p30_full_sp[col], rf_full_sp),
            }
        )
    df_h3 = pd.DataFrame(linhas_h3)
    df_h3.to_csv(OUT_DIR / "pares_30_estatistica.csv", index=False)

    h3_oos_pos = int((df_h3["alfa_anual_oos"] > 0).sum())
    h3_oos_sig = int(((df_h3["alfa_anual_oos"] > 0) & (df_h3["p_uni_oos"] < 0.05)).sum())
    h3_full_pos = int((df_h3["alfa_anual_full"] > 0).sum())
    h3_full_sig = int(((df_h3["alfa_anual_full"] > 0) & (df_h3["p_uni_full"] < 0.05)).sum())

    # Matrizes MMc x MMl para mapas de calor
    df_h3.pivot(index="mmc", columns="mml", values="alfa_anual_oos").to_csv(OUT_DIR / "matriz_alfa_oos.csv")
    df_h3.pivot(index="mmc", columns="mml", values="sharpe_oos").to_csv(OUT_DIR / "matriz_sharpe_oos.csv")

    # --- 3. H4 e comparações via Bootstrap Estacionário Pareado (B=10.000, seed=42) ---
    r_wf_sp = compor_no_calendario(df_var["WF_Principal_VT40_015"], datas_oos_sp)
    r_puro_sp = compor_no_calendario(df_var["WF_CruzamentoPuro_VT40_015"], datas_oos_sp)
    r_ens_sp = compor_no_calendario(df_var["Ensemble_30Pares_VT40_015"], datas_oos_sp)

    boot_comparacoes = {
        "H4_Principal_menos_CruzamentoPuro": bootstrap_diferenca_sharpe(
            r_wf_sp, r_puro_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
        "WF_Principal_menos_BTC_VT40": bootstrap_diferenca_sharpe(
            r_wf_sp, r_vt_oos_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
        "WF_Principal_menos_BTC_BH": bootstrap_diferenca_sharpe(
            r_wf_sp, r_btc_oos_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
        "CruzamentoPuro_menos_BTC_VT40": bootstrap_diferenca_sharpe(
            r_puro_sp, r_vt_oos_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
        "CruzamentoPuro_menos_BTC_BH": bootstrap_diferenca_sharpe(
            r_puro_sp, r_btc_oos_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
        "CruzamentoPuro_menos_SP500": bootstrap_diferenca_sharpe(
            r_puro_sp, r_sp500_oos_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
        "Ensemble_menos_BTC_VT40": bootstrap_diferenca_sharpe(
            r_ens_sp, r_vt_oos_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
        "Ensemble_menos_BTC_BH": bootstrap_diferenca_sharpe(
            r_ens_sp, r_btc_oos_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
        "Ensemble_menos_SP500": bootstrap_diferenca_sharpe(
            r_ens_sp, r_sp500_oos_sp, rf_oos_sp, n_reps=10_000, seed=42
        ),
    }

    # --- 4. Teste SPA de Hansen sobre os 30 pares (OOS) ---
    spa_vs_vt40 = teste_spa_hansen(p30_oos_sp, r_vt_oos_sp, n_reps=10_000, seed=42)
    spa_vs_caixa = teste_spa_hansen(p30_oos_sp, rf_oos_sp, n_reps=10_000, seed=42)

    # --- 5. Deflated Sharpe Ratio (DSR) com N bruto e N_efetivo ---
    # Monta painel de retornos S&P 500 de todas as séries OOS BTC para estimar N_efetivo
    cols_oos_btc = [
        c for c in df_var.columns
        if not c.startswith("ALT_") and c != "WF_CorteFixo_VT40_015"
    ]
    painel_btc_oos = pd.concat(
        [_compor_df_para_sp(df_var[cols_oos_btc], datas_oos_sp), p30_oos_sp],
        axis=1,
    )
    info_neff_oos = n_efetivo_correlacao(painel_btc_oos)
    info_neff_30p = n_efetivo_correlacao(p30_oos_sp)

    # N bruto total de registro_de_testes.csv (todas as 81 execuções!)
    n_bruto_total = int(len(df_reg))
    # Variância dos Sharpes por pregão entre todas as execuções registradas
    var_sr_total = float(df_reg["sharpe_por_pregao"].var(ddof=1))
    var_sr_btc_oos = float(
        df_reg.loc[df_reg["categoria"].isin(["principal", "secundaria", "secundaria_custo", "par_fixo_oos", "exploratorio"]), "sharpe_por_pregao"].var(ddof=1)
    )

    dsr_resultados = []
    for nome, serie_sp in [
        ("WF_Principal_VT40_015", r_wf_sp),
        ("WF_CruzamentoPuro_VT40_015", r_puro_sp),
        ("Ensemble_30Pares_VT40_015", r_ens_sp),
    ]:
        d_bruto = calcular_dsr(serie_sp, rf_oos_sp, n_trials=n_bruto_total, var_sharpes_por_pregao=var_sr_total)
        d_eff = calcular_dsr(serie_sp, rf_oos_sp, n_trials=info_neff_oos["n_efetivo"], var_sharpes_por_pregao=var_sr_btc_oos)
        dsr_resultados.append(
            {
                "modelo": nome,
                "sharpe_por_pregao": d_bruto["sr_por_pregao"],
                "skewness": d_bruto["skewness"],
                "curtose_bruta": d_bruto["curtose_bruta"],
                "n_bruto": n_bruto_total,
                "sr0_n_bruto": d_bruto["sr_0_esperado_max"],
                "dsr_n_bruto": d_bruto["dsr"],
                "n_efetivo_btc_oos": info_neff_oos["n_efetivo"],
                "sr0_n_efetivo": d_eff["sr_0_esperado_max"],
                "dsr_n_efetivo": d_eff["dsr"],
            }
        )
    df_dsr = pd.DataFrame(dsr_resultados)
    df_dsr.to_csv(OUT_DIR / "dsr_resultados.csv", index=False)

    # --- 6. Vereditos formais H1–H4 ---
    h1_row = df_nw.loc[df_nw["modelo"] == "WF_Principal_VT40_015"].iloc[0]
    m_wf = df_met_e5.loc[df_met_e5["nome"] == "WF_Principal_VT40_015"].iloc[0]
    m_exp = df_met_e5.loc[df_met_e5["nome"] == "BTC_ExpMedia_RebalSP500_0"].iloc[0]
    h4_res = boot_comparacoes["H4_Principal_menos_CruzamentoPuro"]

    vereditos = {
        "H1": {
            "descricao": "Alfa OOS positivo vs BTC (NW 1994, unilateral, p < 0,05)",
            "alfa_anualizado": float(h1_row["alfa_anualizado"]),
            "beta": float(h1_row["beta"]),
            "t_alfa": float(h1_row["t_alfa"]),
            "p_unilateral": float(h1_row["p_alfa_unilateral"]),
            "lags_nw": int(h1_row["lags_nw"]),
            "aprovada": bool(h1_row["alfa_anualizado"] > 0 and h1_row["p_alfa_unilateral"] < 0.05),
        },
        "H2": {
            "descricao": "MaxDD OOS menor que BTC com mesma exposição média (rebal S&P 500)",
            "max_dd_wf": float(m_wf["max_dd_sp500"]),
            "max_dd_btc_exp_media": float(m_exp["max_dd_sp500"]),
            "aprovada": bool(m_wf["max_dd_sp500"] > m_exp["max_dd_sp500"]),
        },
        "H3": {
            "descricao": ">= 20 dos 30 pares com alfa > 0 no OOS",
            "oos_alfa_pos": h3_oos_pos,
            "oos_p_lt_005": h3_oos_sig,
            "full_alfa_pos": h3_full_pos,
            "full_p_lt_005": h3_full_sig,
            "aprovada": bool(h3_oos_pos >= 20),
        },
        "H4": {
            "descricao": "Confirmação melhora Sharpe vs cruzamento puro (IC 90% inf > 0)",
            "diff_sharpe": float(h4_res["diff_observada"]),
            "ic90": h4_res["ic90"],
            "ic95": h4_res["ic95"],
            "b_medio": float(h4_res["b_medio"]),
            "aprovada": bool(h4_res["h4_aprovada"]),
        },
    }

    resumo = {
        "validacao_cruzada_statsmodels_nw": validacao_sm,
        "vereditos": vereditos,
        "bootstrap_comparacoes": boot_comparacoes,
        "spa_vs_btc_vt40": spa_vs_vt40,
        "spa_vs_caixa_dtb3": spa_vs_caixa,
        "n_efetivo_painel_btc_oos": info_neff_oos,
        "n_efetivo_30_pares_oos": info_neff_30p,
        "var_sharpes_total_por_pregao": var_sr_total,
        "var_sharpes_btc_oos_por_pregao": var_sr_btc_oos,
        "n_bruto_registro": n_bruto_total,
    }
    (OUT_DIR / "resumo_etapa7.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== VALIDAÇÃO CRUZADA NEWEY-WEST (statsmodels vs src.estatistica) ===")
    print(json.dumps(validacao_sm, indent=2))
    print("\n=== VEREDITOS H1–H4 ===")
    print(json.dumps(vereditos, indent=2, ensure_ascii=False))
    print("\n=== REGRESSÃO NW (PRINCIPAIS VARIANTES) ===")
    print(df_nw[["modelo", "alfa_anualizado", "beta", "t_alfa", "p_alfa_unilateral", "lags_nw"]].to_string(index=False))
    print("\n=== SPA DE HANSEN (30 PARES, OOS, B=10.000) ===")
    print("vs BTC_VT40:", json.dumps(spa_vs_vt40, ensure_ascii=False))
    print("vs DTB3:", json.dumps(spa_vs_caixa, ensure_ascii=False))
    print("\n=== BOOTSTRAP ESTACIONÁRIO PAREADO (CANDIDATAS VS BENCHMARKS) ===")
    for k, v in boot_comparacoes.items():
        print(f"{k:36s}: diff={v['diff_observada']:+.3f}  IC90=[{v['ic90'][0]:+.3f}, {v['ic90'][1]:+.3f}]  IC95=[{v['ic95'][0]:+.3f}, {v['ic95'][1]:+.3f}]  b={v['b_medio']:.1f}")
    print("\n=== DEFLATED SHARPE RATIO (DSR) ===")
    print(df_dsr.to_string(index=False))
    print("\n=== N_EFETIVO ===")
    print("Painel BTC OOS:", info_neff_oos)
    print("30 pares OOS:", info_neff_30p)


if __name__ == "__main__":
    main()
