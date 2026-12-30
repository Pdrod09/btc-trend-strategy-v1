"""Paper trading exploratório (somente simulação) para WF_CruzamentoPuro_VT40_015.

AVISO:
- Modelo marcado como EXPLORATÓRIO (sem significância estatística comprovada).
- PROIBIDO enviar ordens reais, usar dinheiro real ou pedir chaves de API de negociação.
- Reutiliza exatamente os mesmos módulos do backtest (`src.dados`, `src.sinais`,
  `src.posicao`, `src.backtest`).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.backtest import ConfigBacktest, selecionar_melhor_par, simular_btc_vt_sem_sinal
from src.dados import (
    baixar_fred_dtb3,
    baixar_yahoo,
    carregar_serie,
    converter_dtb3_diario,
    ultimo_dia_utc_fechado,
)
from src.posicao import calcular_vol_anualizada, peso_vol_targeting
from src.sinais import atualizar_estado, calcular_sinais_brutos

BASE_DIR = Path("paper_trading")
CONFIG_PATH = BASE_DIR / "config.yaml"
STATE_PATH = BASE_DIR / "state.json"
HIST_DIARIO_PATH = BASE_DIR / "historico_diario.csv"
HIST_ORDENS_PATH = BASE_DIR / "historico_ordens.csv"
OUT_DIR = BASE_DIR / "outputs"


def carregar_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_backtest_de_yaml(cfg_yaml: dict[str, Any], mmc: int, mml: int) -> ConfigBacktest:
    p = cfg_yaml["parametros"]
    return ConfigBacktest(
        mmc=int(mmc),
        mml=int(mml),
        tipo_media=str(p["tipo_media"]),
        com_direcao=bool(p["com_direcao"]),
        persistente_3d=bool(p["persistente_3d"]),
        intervalo_decisao=int(p["intervalo_decisao"]),
        offset_ciclo=int(p["offset_ciclo"]),
        metodo_tamanho=str(p["metodo_tamanho"]),
        vol_alvo=float(p["vol_alvo"]),
        janela_vol=int(p["janela_vol"]),
        custo_one_way=float(p["custo_one_way"]),
        lag_execucao=int(p["lag_execucao"]),
    )


def estado_inicial_de_config(cfg_yaml: dict[str, Any]) -> dict[str, Any]:
    p = cfg_yaml["parametros"]
    wf = cfg_yaml["walk_forward"]
    ei = cfg_yaml["estado_inicial"]
    return {
        "modelo": cfg_yaml["modelo"]["nome"],
        "classificacao": cfg_yaml["modelo"]["classificacao"],
        "ultima_data_processada": ei["data_base"],
        "ultima_reotimizacao": wf["ultima_reotimizacao"],
        "mmc": int(p["mmc_inicial"]),
        "mml": int(p["mml_inicial"]),
        "sharpe_treino_ultimo_par": float(wf["sharpe_treino_ultimo_par"]),
        "estado_decisao": int(ei["estado_decisao"]),
        "estado_execucao": int(ei["estado_execucao"]),
        "peso_atual": float(ei["peso_atual"]),
        "capital_virtual": float(ei["capital_virtual_inicial"]),
        "capital_virtual_inicial": float(ei["capital_virtual_inicial"]),
        "ordem_pendente": ei["ordem_pendente"],
    }


def carregar_ou_iniciar_estado(state_path: Path, cfg_yaml: dict[str, Any]) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return estado_inicial_de_config(cfg_yaml)


def precisa_reotimizar(
    data_atual: pd.Timestamp,
    ultima_reotimizacao: pd.Timestamp,
    mes: int,
    dia: int,
) -> bool:
    """Retorna True se o aniversário anual chegou/passou e ainda não foi executado neste ano."""
    try:
        aniversario = pd.Timestamp(year=data_atual.year, month=mes, day=dia)
    except ValueError:
        aniversario = pd.Timestamp(year=data_atual.year, month=mes, day=28)
    return data_atual >= aniversario and ultima_reotimizacao < aniversario


def processar_dias_fechados(
    precos: pd.Series,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
    cfg_yaml: dict[str, Any],
    estado: dict[str, Any],
    agora_utc: pd.Timestamp | None = None,
    reotimizar: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Avança o paper trading de forma causal, idempotente e tolerante a dias perdidos.

    Ignora sempre qualquer candle UTC ainda aberto (data > ultimo_dia_utc_fechado).
    """
    precos = precos.sort_index()
    if agora_utc is not None:
        corte_utc = ultimo_dia_utc_fechado(agora_utc)
        precos = precos.loc[precos.index <= corte_utc]

    rf = rf_diario.reindex(precos.index)
    if rf.isna().any():
        # Forward fill adicional para atrasos de publicação em dias úteis
        rf = rf.ffill()
    if rf.isna().any():
        raise ValueError("DTB3 sem valor disponível após forward fill.")

    st = dict(estado)
    ultima_data = pd.Timestamp(st["ultima_data_processada"])
    novas_datas = precos.index[precos.index > ultima_data]
    if novas_datas.empty:
        return st, pd.DataFrame(), pd.DataFrame()

    p = cfg_yaml["parametros"]
    wf = cfg_yaml["walk_forward"]
    data_ancora = pd.Timestamp(p["data_ancora_ciclo"])
    intervalo = int(p["intervalo_decisao"])
    offset = int(p["offset_ciclo"])
    custo_ow = float(p["custo_one_way"])
    lag_exec = int(p["lag_execucao"])
    anos_treino = int(wf["anos_treino"])
    mes_reot = int(wf["mes_reotimizacao"])
    dia_reot = int(wf["dia_reotimizacao"])

    rets = precos.pct_change().fillna(0.0)
    vol_anual = calcular_vol_anualizada(precos.pct_change(), janela=int(p["janela_vol"]))
    pesos_vt = peso_vol_targeting(vol_anual, vol_alvo=float(p["vol_alvo"]))

    mmc = int(st["mmc"])
    mml = int(st["mml"])
    cfg_bt = config_backtest_de_yaml(cfg_yaml, mmc, mml)
    df_sig = calcular_sinais_brutos(
        precos, mmc=mmc, mml=mml, tipo=cfg_bt.tipo_media, com_direcao=cfg_bt.com_direcao
    )

    novas_linhas: list[dict[str, Any]] = []
    novas_ordens: list[dict[str, Any]] = []
    ultima_reot = pd.Timestamp(st["ultima_reotimizacao"])

    for d in novas_datas:
        # 0. Reotimização anual (executa apenas 1 vez por aniversário, mesmo com dias perdidos).
        if reotimizar and precisa_reotimizar(d, ultima_reot, mes_reot, dia_reot):
            d_tr_fim = d - pd.Timedelta(days=1)
            d_tr_ini = pd.Timestamp(year=d.year - anos_treino, month=mes_reot, day=dia_reot)
            par_novo, sr_tr, _ = selecionar_melhor_par(
                precos=precos.loc[:d_tr_fim],
                rf_diario=rf.loc[:d_tr_fim],
                datas_sp500=datas_sp500,
                inicio_treino=d_tr_ini,
                fim_treino=d_tr_fim,
                config_base=cfg_bt,
                data_ancora=data_ancora,
            )
            mmc, mml = par_novo
            cfg_bt = replace(cfg_bt, mmc=mmc, mml=mml)
            df_sig = calcular_sinais_brutos(
                precos, mmc=mmc, mml=mml, tipo=cfg_bt.tipo_media, com_direcao=cfg_bt.com_direcao
            )
            ultima_reot = d
            st["ultima_reotimizacao"] = d.strftime("%Y-%m-%d")
            st["mmc"] = mmc
            st["mml"] = mml
            st["sharpe_treino_ultimo_par"] = float(sr_tr)

        r_ativo = float(rets.loc[d])
        r_rf = float(rf.loc[d])
        w_prev = float(st["peso_atual"])
        estado_exec = int(st["estado_execucao"])
        estado_dec = int(st["estado_decisao"])
        capital_antes = float(st["capital_virtual"])

        # 1. Rendimento bruto do dia `d` com o peso herdado de `d-1`.
        rb = w_prev * r_ativo + (1.0 - w_prev) * r_rf
        fator = 1.0 + rb
        w_atual = (w_prev * (1.0 + r_ativo)) / fator if fator > 0.0 else 0.0

        # 2. Executa ordem pendente agendada para o fechamento de `d`.
        custo_dia = 0.0
        giro_dia = 0.0
        ordem = st.get("ordem_pendente")
        if ordem is not None and pd.Timestamp(ordem["data_execucao"]) == d:
            w_alvo = float(ordem["w_alvo"])
            novo_est_exec = int(ordem["estado_alvo"])
            delta_w = w_alvo - w_atual
            giro_dia = abs(delta_w)
            custo_dia = custo_ow * giro_dia
            troca_estado = novo_est_exec != estado_exec

            novas_ordens.append(
                {
                    "data_decisao": ordem["data_decisao"],
                    "data_execucao": d.strftime("%Y-%m-%d"),
                    "par": ordem["par"],
                    "estado_antes": estado_exec,
                    "estado_depois": novo_est_exec,
                    "troca_estado": troca_estado,
                    "w_antes_drift": w_prev,
                    "w_atual_pos_drift": w_atual,
                    "w_alvo": w_alvo,
                    "delta_w": delta_w,
                    "custo": custo_dia,
                    "custo_usd": capital_antes * (1.0 + rb) * custo_dia,
                }
            )
            estado_exec = novo_est_exec
            w_prev = w_alvo
            st["ordem_pendente"] = None
        else:
            w_prev = w_atual

        ret_liq = (1.0 + rb) * (1.0 - custo_dia) - 1.0
        capital_depois = capital_antes * (1.0 + ret_liq)

        # 3. Decisão no fechamento de `d` (ciclo contínuo ancorado em data_ancora_ciclo).
        if ((d - data_ancora).days % intervalo) == (offset % intervalo):
            sig_val = float(df_sig.loc[d, "direcao"])
            if np.isfinite(sig_val):
                estado_dec = atualizar_estado(estado_dec, sig_val)
            w_t = float(pesos_vt.loc[d]) if estado_dec == 1 else 0.0
            d_exec = d + pd.Timedelta(days=lag_exec)
            st["ordem_pendente"] = {
                "data_decisao": d.strftime("%Y-%m-%d"),
                "data_execucao": d_exec.strftime("%Y-%m-%d"),
                "par": f"{mmc}/{mml}",
                "estado_alvo": int(estado_dec),
                "w_alvo": float(w_t),
            }

        st["estado_decisao"] = estado_dec
        st["estado_execucao"] = estado_exec
        st["peso_atual"] = w_prev
        st["capital_virtual"] = capital_depois
        st["ultima_data_processada"] = d.strftime("%Y-%m-%d")

        novas_linhas.append(
            {
                "Date": d.strftime("%Y-%m-%d"),
                "close_btc": float(precos.loc[d]),
                "rf_diario": r_rf,
                "ret_bruto": rb,
                "ret_liq": ret_liq,
                "capital_virtual": capital_depois,
                "peso_inicio": float(estado["peso_atual"]) if not novas_linhas else novas_linhas[-1]["peso_fim"],
                "peso_fim": w_prev,
                "estado": estado_exec,
                "turnover": giro_dia,
                "custo": custo_dia,
                "mmc_ativo": mmc,
                "mml_ativo": mml,
            }
        )

    return st, pd.DataFrame(novas_linhas), pd.DataFrame(novas_ordens)


def gerar_relatorio_acompanhamento(
    cfg_yaml: dict[str, Any],
    estado: dict[str, Any],
    hist_diario: pd.DataFrame,
    btc: pd.Series,
    sp500: pd.Series,
    rf_diario: pd.Series,
    out_dir: Path = OUT_DIR,
) -> Path:
    """Gera gráfico do capital virtual líquido vs. benchmarks e resumo markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap_ini = float(estado["capital_virtual_inicial"])
    data_base = pd.Timestamp(cfg_yaml["estado_inicial"]["data_base"])
    data_fim = pd.Timestamp(estado["ultima_data_processada"])

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    if not hist_diario.empty:
        hd = hist_diario.copy()
        hd["Date"] = pd.to_datetime(hd["Date"])
        hd = hd.set_index("Date").sort_index()
        datas_eq = pd.DatetimeIndex([data_base]).append(hd.index)
        vals_eq = np.concatenate([[cap_ini], hd["capital_virtual"].to_numpy(dtype=float)])
        ax.plot(datas_eq, vals_eq, label=f"{estado['modelo']} (EXPLORATÓRIA)", linewidth=2.0, color="#1f77b4")

        btc_sub = btc.loc[data_base:data_fim]
        if len(btc_sub) >= 2:
            eq_btc = cap_ini * (btc_sub / btc_sub.iloc[0])
            ax.plot(eq_btc.index, eq_btc, label="BTC Buy & Hold", linewidth=1.2, alpha=0.85, color="#ff7f0e")

            df_vt, _ = simular_btc_vt_sem_sinal(
                precos=btc,
                rf_diario=rf_diario,
                inicio=btc_sub.index[1],
                data_ancora=pd.Timestamp(cfg_yaml["parametros"]["data_ancora_ciclo"]),
                fim=data_fim,
                vol_alvo=float(cfg_yaml["parametros"]["vol_alvo"]),
                custo_one_way=float(cfg_yaml["parametros"]["custo_one_way"]),
            )
            eq_vt = np.concatenate([[cap_ini], cap_ini * (1.0 + df_vt["ret_liq"]).cumprod().to_numpy()])
            ax.plot(pd.DatetimeIndex([data_base]).append(df_vt.index), eq_vt, label="BTC VT40 sem sinal (0,15%)", linewidth=1.2, alpha=0.85, color="#2ca02c")

        sp_sub = sp500.loc[data_base:data_fim]
        if len(sp_sub) >= 2:
            eq_sp = cap_ini * (sp_sub / sp_sub.iloc[0])
            ax.plot(eq_sp.index, eq_sp, label="S&P 500 Total Return", linewidth=1.2, alpha=0.8, color="#7f7f7f")
    else:
        ax.scatter([data_base], [cap_ini], color="#1f77b4", s=60, label=f"{estado['modelo']} (início: {cap_ini:,.0f})")

    ax.set_title(f"Paper Trading ({estado['classificacao']}) — {estado['modelo']}")
    ax.set_xlabel("Data (UTC)")
    ax.set_ylabel("Capital virtual líquido (USD)")
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig_path = out_dir / "acompanhamento.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    md_path = out_dir / "status_relatorio.md"
    ordem_txt = json.dumps(estado.get("ordem_pendente"), ensure_ascii=False)
    md = (
        f"# Paper Trading — `{estado['modelo']}` (**{estado['classificacao']}**)\n\n"
        f"> Simulação sem dinheiro real e sem chaves de API. Modelo não possui significância estatística comprovada.\n\n"
        f"- **Última data processada (UTC fechado)**: `{estado['ultima_data_processada']}`\n"
        f"- **Última reotimização anual**: `{estado['ultima_reotimizacao']}`\n"
        f"- **Par ativo**: `{estado['mmc']}/{estado['mml']}`\n"
        f"- **Estado**: `{'COMPRADO' if estado['estado_execucao'] == 1 else 'CAIXA'}` (peso atual: `{estado['peso_atual']:.4f}`)\n"
        f"- **Capital virtual líquido**: `${estado['capital_virtual']:,.2f}` (inicial: `${cap_ini:,.2f}`)\n"
        f"- **Ordem pendente**: `{ordem_txt}`\n"
        f"- **Gráfico**: `acompanhamento.png`\n"
    )
    md_path.write_text(md, encoding="utf-8")
    return fig_path


def _baixar_ou_carregar_dados(cfg_yaml: dict[str, Any], offline: bool, fim_str: str) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    inicio = "2014-09-01"
    if offline:
        btc = carregar_serie("BTC-USD")["Close"].loc[:fim_str]
        sp500 = carregar_serie("^SP500TR")["Close"].loc[:fim_str]
        dtb3 = carregar_serie("DTB3")
        return btc, sp500, dtb3

    btc = baixar_yahoo(cfg_yaml["modelo"]["ticker"], inicio, fim_str)["Close"]
    sp500 = baixar_yahoo(cfg_yaml["modelo"]["benchmark_sp500"], inicio, fim_str)["Close"]
    dtb3 = baixar_fred_dtb3(inicio, fim_str)
    return btc, sp500, dtb3


def executar_paper_trading(offline: bool = False, agora_utc: pd.Timestamp | None = None) -> dict[str, Any]:
    cfg_yaml = carregar_config(CONFIG_PATH)
    estado = carregar_ou_iniciar_estado(STATE_PATH, cfg_yaml)

    ref_utc = pd.Timestamp.now(tz="UTC") if agora_utc is None else pd.Timestamp(agora_utc)
    corte_str = ultimo_dia_utc_fechado(ref_utc).strftime("%Y-%m-%d")

    btc, sp500, dtb3 = _baixar_ou_carregar_dados(cfg_yaml, offline=offline, fim_str=corte_str)
    rf_diario = converter_dtb3_diario(dtb3, btc.index)

    novo_estado, df_novos, df_ordens = processar_dias_fechados(
        precos=btc,
        rf_diario=rf_diario,
        datas_sp500=sp500.index,
        cfg_yaml=cfg_yaml,
        estado=estado,
        agora_utc=ref_utc,
        reotimizar=True,
    )

    if HIST_DIARIO_PATH.exists():
        hist_ant = pd.read_csv(HIST_DIARIO_PATH)
        hist_total = pd.concat([hist_ant, df_novos], ignore_index=True).drop_duplicates(subset=["Date"], keep="last")
    else:
        hist_total = df_novos

    if not hist_total.empty:
        hist_total.to_csv(HIST_DIARIO_PATH, index=False)

    if not df_ordens.empty:
        if HIST_ORDENS_PATH.exists():
            ord_ant = pd.read_csv(HIST_ORDENS_PATH)
            ord_total = pd.concat([ord_ant, df_ordens], ignore_index=True).drop_duplicates(
                subset=["data_decisao", "data_execucao"], keep="last"
            )
        else:
            ord_total = df_ordens
        ord_total.to_csv(HIST_ORDENS_PATH, index=False)

    STATE_PATH.write_text(json.dumps(novo_estado, indent=2, ensure_ascii=False), encoding="utf-8")
    gerar_relatorio_acompanhamento(cfg_yaml, novo_estado, hist_total, btc, sp500, rf_diario, OUT_DIR)
    return novo_estado


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Executa paper trading exploratório (sem ordens reais).")
    parser.add_argument("--offline", action="store_true", help="Usa dados locais de data/raw/ em vez de baixar.")
    args = parser.parse_args()
    res = executar_paper_trading(offline=args.offline)
    print(json.dumps(res, indent=2, ensure_ascii=False))
