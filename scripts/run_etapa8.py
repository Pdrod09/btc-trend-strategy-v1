"""Etapa 8: Gera os 8 gráficos obrigatórios (PNG), tabela única e relatorio.pdf (UTF-8)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fpdf import FPDF

from src.dados import carregar_serie, compor_no_calendario, converter_dtb3_diario
from src.metricas import (
    curva_capital,
    retornos_anuais,
    serie_drawdown,
    sharpe_movel_1a,
)

INICIO_OOS = pd.Timestamp("2018-04-07")
DATA_FIM = pd.Timestamp("2026-12-28")

OUT_E5 = Path("outputs/etapa5")
OUT_E6 = Path("outputs/etapa6")
OUT_E7 = Path("outputs/etapa7")
FIG_DIR = Path("outputs/figuras")
OUT_E8 = Path("outputs/etapa8")
PDF_PATH = Path("relatorio.pdf")

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_REG = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"
FONT_OBLIQ = FONT_DIR / "DejaVuSans-Oblique.ttf"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
    }
)


def _fmt_pct(v: float, casas: int = 2) -> str:
    if pd.isna(v):
        return "—"
    return f"{v * 100:.{casas}f}%".replace(".", ",")


def _fmt_num(v: float, casas: int = 3) -> str:
    if pd.isna(v):
        return "—"
    return f"{v:.{casas}f}".replace(".", ",")


def _gerar_figuras(
    btc: pd.Series,
    sp500: pd.Series,
    rf_diario: pd.Series,
    datas_oos_sp: pd.DatetimeIndex,
    df_wf: pd.DataFrame,
    df_trades: pd.DataFrame,
    df_janelas: pd.DataFrame,
    df_bench: pd.DataFrame,
    df_met_e5: pd.DataFrame,
    df_reg: pd.DataFrame,
    mat_sr: pd.DataFrame,
    mat_alfa: pd.DataFrame,
) -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # Séries alinhadas ao calendário S&P 500
    r_wf_sp = compor_no_calendario(df_wf["ret_liq"], datas_oos_sp)
    r_btc_sp = compor_no_calendario(df_bench["btc_bh_ret"], datas_oos_sp)
    r_vt_sp = compor_no_calendario(df_bench["btc_vt40_ret_liq"], datas_oos_sp)
    r_sp_sp = sp500.reindex(datas_oos_sp).pct_change().iloc[1:]
    rf_sp = compor_no_calendario(rf_diario, datas_oos_sp)
    exp_media = float(df_met_e5.loc[df_met_e5["nome"] == "WF_Principal_VT40_015", "exposicao_media"].iloc[0])
    r_exp_sp = exp_media * r_btc_sp + (1.0 - exp_media) * rf_sp

    # --- Fig 1: Curva de capital líquida (escala logarítmica) ---
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(r_wf_sp.index, curva_capital(r_wf_sp), label="WF Principal (VT40, 0,15%)", linewidth=2.0, color="#1f77b4")
    ax.plot(r_btc_sp.index, curva_capital(r_btc_sp), label="BTC Buy & Hold", linewidth=1.3, alpha=0.85, color="#ff7f0e")
    ax.plot(r_vt_sp.index, curva_capital(r_vt_sp), label="BTC VT40 sem sinal (0,15%)", linewidth=1.3, alpha=0.85, color="#2ca02c")
    ax.plot(r_exp_sp.index, curva_capital(r_exp_sp), label=f"BTC Exp. Média ({_fmt_pct(exp_media, 1)}, rebal. S&P)", linewidth=1.2, linestyle="--", color="#9467bd")
    ax.plot(r_sp_sp.index, curva_capital(r_sp_sp), label="S&P 500 Total Return", linewidth=1.3, alpha=0.85, color="#7f7f7f")
    ax.set_yscale("log")
    ax.set_title("Figura 1 — Curva de capital líquida no OOS (escala logarítmica, base = 1,00)")
    ax.set_xlabel("Data (pregões S&P 500)")
    ax.set_ylabel("Capital acumulado (múltiplo, escala log)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p = FIG_DIR / "fig1_curva_capital_log.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["fig1"] = p

    # --- Fig 2: Drawdown ao longo do tempo ---
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(r_wf_sp.index, serie_drawdown(r_wf_sp) * 100, label="WF Principal (VT40, 0,15%)", linewidth=1.8, color="#1f77b4")
    ax.plot(r_btc_sp.index, serie_drawdown(r_btc_sp) * 100, label="BTC Buy & Hold", linewidth=1.1, alpha=0.75, color="#ff7f0e")
    ax.plot(r_vt_sp.index, serie_drawdown(r_vt_sp) * 100, label="BTC VT40 sem sinal (0,15%)", linewidth=1.1, alpha=0.75, color="#2ca02c")
    ax.plot(r_exp_sp.index, serie_drawdown(r_exp_sp) * 100, label=f"BTC Exp. Média ({_fmt_pct(exp_media, 1)})", linewidth=1.1, linestyle="--", color="#9467bd")
    ax.plot(r_sp_sp.index, serie_drawdown(r_sp_sp) * 100, label="S&P 500 Total Return", linewidth=1.1, alpha=0.75, color="#7f7f7f")
    ax.set_title("Figura 2 — Drawdown líquido ao longo do tempo (OOS, calendário S&P 500)")
    ax.set_xlabel("Data (pregões S&P 500)")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, ncol=2)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p = FIG_DIR / "fig2_drawdown.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["fig2"] = p

    # --- Fig 3: Preço BTC com MMc/MMl por trecho ativo, linhas de troca e trades em t+1 ---
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    btc_oos = btc.loc[INICIO_OOS:DATA_FIM]
    ax.plot(btc_oos.index, btc_oos, color="#222222", linewidth=1.0, alpha=0.85, label="BTC-USD (fechamento UTC)")

    for idx_j, row in df_janelas.iterrows():
        d_i = pd.Timestamp(row["oos_inicio"])
        d_f = pd.Timestamp(row["oos_fim"])
        mmc_j, mml_j = int(row["mmc"]), int(row["mml"])
        sma_c = btc.rolling(mmc_j).mean().loc[d_i:d_f]
        sma_l = btc.rolling(mml_j).mean().loc[d_i:d_f]
        ax.plot(sma_c.index, sma_c, color="#1f77b4", linewidth=0.95, alpha=0.85, label="MMc ativa" if idx_j == 0 else None)
        ax.plot(sma_l.index, sma_l, color="#d62728", linewidth=0.95, alpha=0.85, label="MMl ativa" if idx_j == 0 else None)
        if idx_j > 0:
            ax.axvline(d_i, color="#888888", linestyle=":", linewidth=0.9, alpha=0.8)
        ax.text(d_i + pd.Timedelta(days=12), btc_oos.max() * 1.15, f"{mmc_j}/{mml_j}", fontsize=7, rotation=0, color="#444444")

    trocas = df_trades[df_trades["troca_estado"] == True].copy()
    trocas["data_execucao"] = pd.to_datetime(trocas["data_execucao"])
    compras = trocas[trocas["estado_depois"] == 1]
    vendas = trocas[trocas["estado_depois"] == 0]
    ax.scatter(compras["data_execucao"], btc.reindex(compras["data_execucao"]), marker="^", color="#2ca02c", s=30, zorder=5, label="Compra (execução t+1)")
    ax.scatter(vendas["data_execucao"], btc.reindex(vendas["data_execucao"]), marker="v", color="#d62728", s=30, zorder=5, label="Venda (execução t+1)")

    ax.set_yscale("log")
    ax.set_title("Figura 3 — Preço do BTC (USD), médias ativas por janela e execuções (t+1)")
    ax.set_xlabel("Data (UTC)")
    ax.set_ylabel("Preço BTC-USD (escala log)")
    ax.legend(loc="lower right", fontsize=8, frameon=True, ncol=2)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p = FIG_DIR / "fig3_preco_medias_trades.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["fig3"] = p

    # --- Fig 4: Exposição em BTC ao longo do tempo ---
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.fill_between(df_wf.index, 0, df_wf["peso_inicio"] * 100, color="#1f77b4", alpha=0.45, label="WF Principal (VT40)")
    ax.plot(df_wf.index, df_wf["peso_inicio"] * 100, color="#1f77b4", linewidth=0.8)
    ax.axhline(exp_media * 100, color="#d62728", linestyle="--", linewidth=1.2, label=f"Exposição média ({_fmt_pct(exp_media, 1)})")
    ax.set_ylim(0, 105)
    ax.set_title("Figura 4 — Exposição efetiva em BTC ao longo do tempo (WF Principal, OOS)")
    ax.set_xlabel("Data (UTC)")
    ax.set_ylabel("Fração do capital em BTC (%)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p = FIG_DIR / "fig4_exposicao_btc.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["fig4"] = p

    # --- Fig 5: Mapas de calor de Sharpe líquido e Alfa anualizado ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    sns.heatmap(
        mat_sr, annot=True, fmt=".2f", cmap="RdYlGn", center=0.5,
        ax=axes[0], cbar_kws={"label": "Sharpe líquido"}
    )
    axes[0].set_title("Sharpe líquido OOS (pares fixos)")
    axes[0].set_xlabel("Média longa — MMl (dias)")
    axes[0].set_ylabel("Média curta — MMc (dias)")

    sns.heatmap(
        mat_alfa * 100, annot=True, fmt=".1f", cmap="RdYlGn", center=0.0,
        ax=axes[1], cbar_kws={"label": "Alfa anualizado (%)"}
    )
    axes[1].set_title("Alfa anualizado OOS vs. BTC (%)")
    axes[1].set_xlabel("Média longa — MMl (dias)")
    axes[1].set_ylabel("Média curta — MMc (dias)")

    fig.suptitle("Figura 5 — Estabilidade paramétrica nos 30 pares fixos (OOS, custo 0,15%)", y=1.02, fontsize=11.5)
    fig.tight_layout()
    p = FIG_DIR / "fig5_heatmaps_pares.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["fig5"] = p

    # --- Fig 6: Sharpe móvel de 1 ano (252 pregões) ---
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sm_wf = sharpe_movel_1a(r_wf_sp, rf_sp, janela=252)
    sm_btc = sharpe_movel_1a(r_btc_sp, rf_sp, janela=252)
    sm_vt = sharpe_movel_1a(r_vt_sp, rf_sp, janela=252)
    sm_sp = sharpe_movel_1a(r_sp_sp, rf_sp, janela=252)
    ax.plot(sm_wf.index, sm_wf, label="WF Principal (VT40, 0,15%)", linewidth=1.8, color="#1f77b4")
    ax.plot(sm_btc.index, sm_btc, label="BTC Buy & Hold", linewidth=1.1, alpha=0.8, color="#ff7f0e")
    ax.plot(sm_vt.index, sm_vt, label="BTC VT40 sem sinal (0,15%)", linewidth=1.1, alpha=0.8, color="#2ca02c")
    ax.plot(sm_sp.index, sm_sp, label="S&P 500 Total Return", linewidth=1.1, alpha=0.75, color="#7f7f7f")
    ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--")
    ax.set_title("Figura 6 — Sharpe anualizado móvel de 1 ano (252 pregões S&P 500)")
    ax.set_xlabel("Data (fim da janela móvel)")
    ax.set_ylabel("Sharpe anualizado")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, ncol=2)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p = FIG_DIR / "fig6_sharpe_movel_1a.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["fig6"] = p

    # --- Fig 7: Retornos anuais (barras), anos parciais com asterisco ---
    ra_wf = retornos_anuais(df_wf["ret_liq"], sinalizar_parciais=True) * 100
    ra_btc = retornos_anuais(df_bench["btc_bh_ret"], sinalizar_parciais=True) * 100
    ra_vt = retornos_anuais(df_bench["btc_vt40_ret_liq"], sinalizar_parciais=True) * 100
    # S&P 500 anual no mesmo intervalo
    sp_oos = sp500.loc[INICIO_OOS:DATA_FIM].pct_change().dropna()
    ra_sp = retornos_anuais(sp_oos, sinalizar_parciais=True) * 100
    # Garante rótulos idênticos
    rotulos = list(ra_wf.index)
    df_anuais = pd.DataFrame(
        {
            "WF Principal": ra_wf.values,
            "BTC B&H": ra_btc.reindex(rotulos).values,
            "BTC VT40": ra_vt.reindex(rotulos).values,
            "S&P 500 TR": ra_sp.reindex(rotulos).values,
        },
        index=rotulos,
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(rotulos))
    w = 0.2
    cores = ["#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f"]
    for j, col in enumerate(df_anuais.columns):
        ax.bar(x + (j - 1.5) * w, df_anuais[col], width=w, label=col, color=cores[j])
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(rotulos)
    ax.set_title("Figura 7 — Retornos anuais líquidos no OOS (* = ano parcial)")
    ax.set_xlabel("Ano")
    ax.set_ylabel("Retorno no período (%)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, ncol=2)
    fig.tight_layout()
    p = FIG_DIR / "fig7_retornos_anuais.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["fig7"] = p

    # --- Fig 8: Comparação de Sharpe líquido de todas as variantes vs benchmarks ---
    mask_var = ~df_reg["categoria"].isin(["par_fixo_oos", "par_fixo_full"])
    df_comp = df_reg.loc[mask_var, ["nome", "categoria", "sharpe_liq"]].copy()
    bench_rows = df_met_e5.loc[
        df_met_e5["nome"].isin(["BTC_BuyAndHold", "BTC_VT40_SemSinal_015", "BTC_ExpMedia_RebalSP500_0", "SP500_TR_BuyAndHold"]),
        ["nome", "sharpe_liq"],
    ].copy()
    bench_rows["categoria"] = "benchmark"
    df_plot = pd.concat([df_comp, bench_rows], ignore_index=True).sort_values("sharpe_liq", ascending=True)

    paleta = {
        "principal": "#1f77b4",
        "benchmark": "#333333",
        "secundaria": "#2ca02c",
        "secundaria_custo": "#17becf",
        "altcoin": "#9467bd",
        "exploratorio": "#ff7f0e",
    }
    cores_bar = [paleta.get(c, "#888888") for c in df_plot["categoria"]]

    fig, ax = plt.subplots(figsize=(10, 7.2))
    ax.barh(df_plot["nome"], df_plot["sharpe_liq"], color=cores_bar)
    sr_btc_bh = float(df_met_e5.loc[df_met_e5["nome"] == "BTC_BuyAndHold", "sharpe_liq"].iloc[0])
    sr_sp = float(df_met_e5.loc[df_met_e5["nome"] == "SP500_TR_BuyAndHold", "sharpe_liq"].iloc[0])
    sr_vt = float(df_met_e5.loc[df_met_e5["nome"] == "BTC_VT40_SemSinal_015", "sharpe_liq"].iloc[0])
    ax.axvline(sr_btc_bh, color="#ff7f0e", linestyle="--", linewidth=0.9, label=f"BTC B&H ({_fmt_num(sr_btc_bh)})")
    ax.axvline(sr_sp, color="#555555", linestyle=":", linewidth=1.0, label=f"S&P 500 ({_fmt_num(sr_sp)})")
    ax.axvline(sr_vt, color="#2ca02c", linestyle="-.", linewidth=0.9, label=f"BTC VT40 ({_fmt_num(sr_vt)})")
    ax.set_title("Figura 8 — Sharpe líquido de todas as variantes, altcoins, exploratórios e benchmarks")
    ax.set_xlabel("Sharpe líquido anualizado")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    p = FIG_DIR / "fig8_comparacao_sharpe_variantes.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["fig8"] = p

    return paths


class RelatorioPDF(FPDF):
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, "Pesquisa Quantitativa — Modelo de Tendência em Bitcoin (OOS, líquido de custos)", align="L")
        self.ln(7)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(110, 110, 110)
        self.cell(0, 6, f"Página {self.page_no()}/{{nb}}", align="C")

    def secao(self, titulo: str) -> None:
        self.ln(3)
        self.set_font("DejaVu", "B", 12)
        self.set_text_color(20, 48, 84)
        self.cell(0, 8, titulo, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(20, 48, 84)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2.5)
        self.set_text_color(25, 25, 25)
        self.set_font("DejaVu", "", 9.2)

    def paragrafo(self, texto: str) -> None:
        self.set_font("DejaVu", "", 9.2)
        self.multi_cell(0, 4.8, texto)
        self.ln(2)

    def legenda_grafico(self, img_path: Path, interpretacao: str, largura_mm: float = 180) -> None:
        self.image(str(img_path), x=self.l_margin + (190 - largura_mm) / 2, w=largura_mm)
        self.ln(1.5)
        self.set_font("DejaVu", "I", 8.4)
        self.set_text_color(55, 55, 55)
        self.multi_cell(0, 4.3, interpretacao)
        self.set_text_color(25, 25, 25)
        self.ln(3)


def _construir_pdf(
    paths_fig: dict[str, Path],
    df_tabela_unica: pd.DataFrame,
    df_janelas: pd.DataFrame,
    res_e5: dict,
    res_e7: dict,
    df_nw: pd.DataFrame,
    df_dsr: pd.DataFrame,
    df_regimes: pd.DataFrame,
    audit_manifest: dict,
) -> None:
    pdf = RelatorioPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(10, 14, 10)
    pdf.add_font("DejaVu", "", str(FONT_REG))
    pdf.add_font("DejaVu", "B", str(FONT_BOLD))
    pdf.add_font("DejaVu", "I", str(FONT_OBLIQ))

    # --- Capa / Cabeçalho executivo ---
    pdf.add_page()
    pdf.ln(16)
    pdf.set_font("DejaVu", "B", 19)
    pdf.set_text_color(20, 48, 84)
    pdf.multi_cell(0, 9.5, "Pesquisa Quantitativa:\nModelo de Tendência com Médias Móveis em Bitcoin", align="C")
    pdf.ln(4)
    pdf.set_font("DejaVu", "", 11)
    pdf.set_text_color(70, 70, 70)
    pdf.cell(0, 6, "Avaliação fora da amostra (OOS: 07/04/2018 a 28/12/2026) líquida de custos operacionais (0,15%)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)
    pdf.set_font("DejaVu", "I", 9.2)
    pdf.cell(0, 5.5, "Data do relatório: 29/12/2026  |  Especificação congelada antes do backtest (commit 2f96db8)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5.5, "Repositório: https://github.com/Pdrod09/btc-trend-strategy-v1", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)

    # Caixa de veredito executivo (altura calculada dinamicamente)
    v = res_e7["vereditos"]
    resumo_txt = (
        f"• Pergunta central: há evidência insuficiente de retorno além da exposição simples ao BTC após custos (0,15%).\n"
        f"• H1 (alfa NW > 0 vs. BTC): REJEITADA — alfa = {_fmt_pct(v['H1']['alfa_anualizado'])} a.a., beta = {_fmt_num(v['H1']['beta'])}, t = {_fmt_num(v['H1']['t_alfa'])}, p = {_fmt_num(v['H1']['p_unilateral'])}.\n"
        f"• H2 (MaxDD < BTC exp. média): REJEITADA — {_fmt_pct(v['H2']['max_dd_wf'])} vs. {_fmt_pct(v['H2']['max_dd_btc_exp_media'])}.\n"
        f"• H3 (≥ 20/30 pares com alfa > 0): APROVADA — {v['H3']['oos_alfa_pos']}/30 no OOS ({v['H3']['oos_p_lt_005']}/30 com p < 0,05); completo: {v['H3']['full_alfa_pos']}/30 ({v['H3']['full_p_lt_005']}/30).\n"
        f"• H4 (confirmação melhora Sharpe): REJEITADA — ΔSharpe = {_fmt_num(v['H4']['diff_sharpe'])}, IC 90% = [{_fmt_num(v['H4']['ic90'][0])}; {_fmt_num(v['H4']['ic90'][1])}].\n"
        f"• Paper trading: modelo principal não passou; WF_CruzamentoPuro_VT40_015 (Sharpe 0,766) superou os 3 benchmarks numericamente, sem significância estatística — será implementado na Etapa 9 marcado como EXPLORATÓRIO."
    )
    box_x = 12.0
    box_w = 186.0
    pad_x = 5.0
    pad_top = 4.5
    pad_bottom = 4.5
    titulo_h = 6.5
    gap_titulo = 1.5
    linha_h = 4.9
    texto_w = box_w - 2 * pad_x

    pdf.set_font("DejaVu", "", 9.0)
    linhas_resumo = pdf.multi_cell(texto_w, linha_h, resumo_txt, dry_run=True, output="LINES")
    box_h = pad_top + titulo_h + gap_titulo + len(linhas_resumo) * linha_h + pad_bottom
    box_y = pdf.get_y()

    pdf.set_fill_color(240, 244, 249)
    pdf.set_draw_color(20, 48, 84)
    pdf.set_line_width(0.35)
    pdf.rect(box_x, box_y, box_w, box_h, style="DF")

    pdf.set_xy(box_x + pad_x, box_y + pad_top)
    pdf.set_font("DejaVu", "B", 10.5)
    pdf.set_text_color(20, 48, 84)
    pdf.cell(texto_w, titulo_h, "Resumo Executivo e Vereditos Formais (OOS)", new_x="LMARGIN", new_y="NEXT")

    pdf.set_xy(box_x + pad_x, box_y + pad_top + titulo_h + gap_titulo)
    pdf.set_font("DejaVu", "", 9.0)
    pdf.set_text_color(25, 25, 25)
    pdf.multi_cell(texto_w, linha_h, resumo_txt)
    pdf.set_y(box_y + box_h + 6.0)

    # --- 1. Introdução ---
    pdf.secao("1. Introdução")
    pdf.paragrafo(
        "Este relatório responde a uma pergunta objetiva de pesquisa quantitativa: um modelo de seguimento de tendência "
        "baseado em cruzamento de médias móveis simples em Bitcoin gera retorno além da simples exposição ao próprio Bitcoin, "
        "fora da amostra (OOS) e líquido de todos os custos operacionais (0,15% por operação, one-way)? "
        "Toda a especificação foi congelada em especificacao.md antes da execução de qualquer backtest, e todas as 81 execuções "
        "realizadas foram registradas sem seleção em registro_de_testes.csv."
    )

    # --- 2. Trabalhos Anteriores ---
    pdf.secao("2. Trabalhos Anteriores")
    pdf.paragrafo(
        "1) Hudson, R. & Urquhart, A. (2021). Technical trading and cryptocurrencies. Annals of Operations Research, 297, 191–220 "
        "(DOI: 10.1007/s10479-019-03357-1). Nota de acesso: texto completo sob paywall na Springer; metadados e resumo consultados via RePEc. "
        "Os autores avaliam cerca de 15.000 regras técnicas (incluindo médias móveis) em criptomoedas e documentam retornos ajustados ao risco "
        "favoráveis dentro da amostra, porém ausência de previsibilidade fora da amostra especificamente para o Bitcoin, além de elevada "
        "sensibilidade aos custos de transação."
    )
    pdf.paragrafo(
        "2) Wei, M. Cryptocurrencies and Lucky Factors: the value of technical and fundamental analysis. International Journal of Finance "
        "and Economics (repositório institucional: https://eprints.gla.ac.uk/302711/1/302711.pdf; metadados e resumo acessados via Enlighten/Glasgow). "
        "Aplicando a metodologia Lucky Factors e o teste SPA de Hansen a 7.846 regras técnicas e 59 fatores fundamentalistas em 12 criptomoedas, "
        "o estudo conclui que apenas poucas regras sobrevivem à correção para múltiplos testes, questionando a eficácia robusta da análise técnica."
    )

    # --- 3. Dados, Auditoria e Método ---
    pdf.secao("3. Dados, Auditoria e Metodologia")
    pdf.paragrafo(
        "Foram coletadas séries diárias do Yahoo Finance (BTC-USD, ETH-USD, XRP-USD, LTC-USD e ^SP500TR) e do FRED (DTB3). "
        "A data final comum efetiva com candle UTC fechado em todas as séries cripto e DTB3 é 28/12/2026 (logo 2018* e 2026* são anos parciais). "
        "Auditoria automática confirmou zero duplicatas, zero preços não positivos, zero lacunas de calendário em cripto e zero erros OHLC. "
        "A série DTB3 apresentou 136 NaNs em feriados federais (tratados via forward fill) e 8 observações reais levemente negativas (mínimo -0,05% a.a.). "
        "As datas iniciais efetivas com indicadores completos (MM200 + direção de 3 dias) são: BTC-USD e LTC-USD em 07/04/2015; ETH-USD e XRP-USD em 30/05/2018."
    )
    pdf.paragrafo(
        "O modelo principal decide a cada 3 dias corridos (âncora 07/04/2015): compra quando s_t = dc_t = dl_t = +1, vai para caixa quando os três "
        "são -1 e mantém o estado anterior nos demais casos (inclusive empate zero). O tamanho segue volatility targeting de 40% (desvio padrão amostral "
        "de 30 retornos simples × √365, limitado a 100%), rebalanceado a cada 3 dias enquanto comprado. A ordem é executada no fechamento de t+1 "
        "sobre o peso pós-drift, descontando 0,15% sobre |Δw|; a nova posição rende a partir de t+2. "
        "No walk-forward de 3 anos (aniversário exato 07/04), os 30 pares são simulados começando em caixa com VT 40% e custo 0,15%; o par de maior "
        "Sharpe líquido (datas do S&P 500) é aplicado no ano seguinte herdando o estado real da carteira e sem reiniciar o ciclo de 3 dias."
    )

    # --- 4. Resultados: Brutos vs. Líquidos e Tabela Única ---
    pdf.secao("4. Resultados (Brutos vs. Líquidos) e Tabela Única")
    nota_drift = res_e5["nota_drift_exp_media"]
    pdf.paragrafo(
        f"No OOS (07/04/2018 a 28/12/2026; 2.193 pregões equivalentes no S&P 500), o modelo principal entregou CAGR líquido de 17,67% "
        f"(bruto 18,90%, arrasto de custos de 1,24 p.p./ano com turnover de 6,96×/ano e 52 trocas de estado), volatilidade de 34,42%, "
        f"drawdown máximo de -54,98% (idêntico no calendário S&P 500 e diário) e Sharpe líquido de 0,567 (bruto 0,597). "
        f"Em contraste, o BTC Buy & Hold obteve Sharpe 0,636 (MaxDD -76,63%), o S&P 500 TR obteve Sharpe 0,661 (MaxDD -33,79%) e o "
        f"BTC VT40 sem sinal (custo 0,15%) obteve Sharpe 0,532 (MaxDD -64,59%). "
        f"Nota sobre drift do benchmark de exposição média: um buy-and-hold inicial com 44,04% em BTC e 55,96% em DTB3 teria derivado para "
        f"{_fmt_pct(nota_drift['peso_final_com_drift'])} em BTC, com CAGR {_fmt_pct(nota_drift['cagr_drift_bh'])}, MaxDD {_fmt_pct(nota_drift['max_dd_drift_bh'])} "
        f"e Sharpe {_fmt_num(nota_drift['sharpe_drift_bh'])}."
    )

    # Tabela única compacta
    pdf.set_font("DejaVu", "B", 6.2)
    cols_w = [40, 14, 13, 13, 13, 13, 13, 12, 12, 10, 12, 12, 13]
    headers = ["Estratégia / Variante", "Categ.", "CAGR líq", "CAGR br", "Vol", "MDD SP", "Sharpe", "Sortino", "Calmar", "Ops", "Turn/a", "Arrasto", "Exp.méd"]
    pdf.set_fill_color(225, 232, 242)
    for w, h in zip(cols_w, headers):
        pdf.cell(w, 5.2, h, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("DejaVu", "", 5.6)
    for i, row in df_tabela_unica.iterrows():
        fill = i % 2 == 1
        pdf.set_fill_color(247, 249, 252) if fill else pdf.set_fill_color(255, 255, 255)
        vals = [
            str(row["nome"])[:30],
            str(row["categoria"])[:10],
            _fmt_pct(row["cagr_liq"], 1),
            _fmt_pct(row["cagr_bruto"], 1),
            _fmt_pct(row["vol_anual"], 1),
            _fmt_pct(row["max_dd_sp500"], 1),
            _fmt_num(row["sharpe_liq"], 3),
            _fmt_num(row["sortino_liq"], 2),
            _fmt_num(row["calmar_liq"], 2),
            str(int(row["n_operacoes"])),
            _fmt_num(row["turnover_anual"], 2),
            _fmt_pct(row["arrasto_custos_cagr"], 2),
            _fmt_pct(row["exposicao_media"], 1),
        ]
        for idx_c, (w, val) in enumerate(zip(cols_w, vals)):
            pdf.cell(w, 4.3, val, border=1, align="L" if idx_c < 2 else "R", fill=fill)
        pdf.ln()
    pdf.ln(2)
    pdf.set_font("DejaVu", "I", 7.6)
    pdf.multi_cell(0, 3.8, "Nota: os 60 pares fixos individuais (30 OOS + 30 completo) estão detalhados nos mapas de calor (Figura 5) e integralmente salvos em registro_de_testes.csv (81 execuções).")

    # --- 5. Gráficos Obrigatórios ---
    pdf.add_page()
    pdf.secao("5. Gráficos e Interpretação")

    pdf.legenda_grafico(
        paths_fig["fig1"],
        "Interpretação (Figura 1): Em escala logarítmica, o modelo principal (WF VT40) acompanha a ordem de grandeza do BTC VT40 sem sinal e do benchmark de exposição média constante, mas fica abaixo do BTC Buy & Hold ao final do período devido à menor exposição média (44,0%) e ao atraso em retomadas rápidas. Supera o S&P 500 TR em capital acumulado, porém assumindo volatilidade muito superior (34,4% vs. 19,2%).",
        largura_mm=176,
    )
    pdf.legenda_grafico(
        paths_fig["fig2"],
        "Interpretação (Figura 2): O filtro de tendência reduz significativamente o drawdown máximo em comparação ao BTC Buy & Hold (-55,0% vs. -76,6%) e ao BTC VT40 sem sinal (-64,6%), sobretudo nos bear markets de 2018 e 2022. Contudo, o drawdown ainda é mais profundo do que o de um BTC com a mesma exposição média rebalanceado nos pregões do S&P 500 (-43,7%), o que leva à rejeição formal de H2.",
        largura_mm=176,
    )

    pdf.add_page()
    pdf.legenda_grafico(
        paths_fig["fig3"],
        "Interpretação (Figura 3): A seleção walk-forward oscilou entre pares rápidos em períodos de tendência forte (5/20 em 2018, 10/30 em 2021, 5/30 em 2022–2023) e pares mais lentos após anos de consolidação/volatilidade (50/200 em 2024, 30/200 em 2025–2026). Os marcadores na data de execução (t+1) evidenciam tanto saídas protetivas durante quedas prolongadas quanto whipsaws em mercados laterais.",
        largura_mm=178,
    )
    pdf.legenda_grafico(
        paths_fig["fig4"],
        "Interpretação (Figura 4): A exposição em BTC alterna entre 0% (caixa remunerado em DTB3) e frações limitadas pelo volatility targeting de 40%, resultando em exposição média de 44,0% no OOS e 58,2% do tempo em estado comprado. Em momentos de volatilidade mais contida (ex.: 2023–2025), o peso frequentemente alcança valores entre 70% e 100%, aproximando o risco do ativo puro.",
        largura_mm=176,
    )

    pdf.add_page()
    pdf.legenda_grafico(
        paths_fig["fig5"],
        "Interpretação (Figura 5): Os mapas de calor mostram estabilidade direcional ampla na grade de 30 pares fixos (26/30 com alfa pontual positivo no OOS; Sharpe entre ~0,25 e ~0,82), com leve concentração de melhor desempenho em pares curtos-intermediários (MMc=5 a 15, MMl=20 a 50). Apesar da consistência do sinal pontual (aprovando H3), apenas 2 dos 30 pares atingem p < 0,05 unilateral no OOS.",
        largura_mm=184,
    )
    pdf.legenda_grafico(
        paths_fig["fig6"],
        "Interpretação (Figura 6): O Sharpe móvel de 1 ano confirma forte dependência de regime: a estratégia evita parte das perdas extremas no fim de 2018 e protege capital em 2022, mas frequentemente fica atrás do BTC Buy & Hold em fases de rali acelerado. A linha frequentemente oscila em torno de zero entre 2022 e 2026, ilustrando o baixo poder estatístico em horizontes curtos.",
        largura_mm=176,
    )

    pdf.add_page()
    pdf.legenda_grafico(
        paths_fig["fig7"],
        "Interpretação (Figura 7): Os retornos anuais (anos parciais sinalizados com asterisco: 2018* e 2026*) revelam o perfil assimétrico do seguimento de tendência: perdas muito menores que o BTC em anos de queda (2018* e 2022), participação parcial nas grandes altas (2019–2021 e 2023–2024) e desempenho sensível a reversões bruscas dentro do mesmo ano.",
        largura_mm=176,
    )
    pdf.legenda_grafico(
        paths_fig["fig8"],
        "Interpretação (Figura 8): A comparação global de Sharpe líquido destaca que apenas duas variantes secundárias em BTC — WF_CruzamentoPuro_VT40_015 (0,766) e Ensemble_30Pares_VT40_015 (0,695) — superaram simultaneamente BTC B&H (0,636), S&P 500 TR (0,661) e BTC VT40 sem sinal (0,532). As altcoins sem reotimização ficaram bem abaixo (0,17–0,41), e o atraso extra de execução (lag=2, exploratório) derrubou o Sharpe para 0,308.",
        largura_mm=172,
    )

    # --- 6. Inferência Estatística ---
    pdf.add_page()
    pdf.secao("6. Inferência Estatística (H1–H4, SPA e DSR)")
    sm_val = res_e7["validacao_cruzada_statsmodels_nw"]
    pdf.paragrafo(
        f"Os erros-padrão de Newey-West (1994) implementados em src/estatistica.py foram validados contra statsmodels 0.15.0 "
        f"(diferença máxima no alfa = {sm_val['diff_alfa']:.2e} e no erro-padrão = {sm_val['diff_se']:.2e}). "
        f"O teste SPA de Hansen (B=10.000, semente 42) sobre os 30 pares fixos no OOS retornou p_consistent = "
        f"{_fmt_num(res_e7['spa_vs_btc_vt40']['p_consistent'])} contra BTC VT40 sem sinal (T = {_fmt_num(res_e7['spa_vs_btc_vt40']['t_spa'])}) "
        f"e p_consistent = {_fmt_num(res_e7['spa_vs_caixa_dtb3']['p_consistent'])} contra caixa/DTB3 (T = {_fmt_num(res_e7['spa_vs_caixa_dtb3']['t_spa'])})."
    )

    # Tabela DSR
    pdf.set_font("DejaVu", "B", 7.8)
    pdf.cell(0, 5.5, "Deflated Sharpe Ratio (DSR — Sharpe por pregão não anualizado, curtose bruta fisher=False)", new_x="LMARGIN", new_y="NEXT")
    w_dsr = [52, 22, 20, 20, 18, 22, 18, 18]
    h_dsr = ["Modelo", "SR/pregão", "Skewness", "Curtose", "N bruto", "DSR (N=81)", "N efet.", "DSR (N_eff)"]
    pdf.set_fill_color(225, 232, 242)
    for w, h in zip(w_dsr, h_dsr):
        pdf.cell(w, 5.0, h, border=1, align="C", fill=True)
    pdf.ln()
    pdf.set_font("DejaVu", "", 7.5)
    for _, r in df_dsr.iterrows():
        vals = [
            str(r["modelo"]),
            _fmt_num(r["sharpe_por_pregao"], 4),
            _fmt_num(r["skewness"], 2),
            _fmt_num(r["curtose_bruta"], 2),
            str(int(r["n_bruto"])),
            _fmt_num(r["dsr_n_bruto"], 3),
            _fmt_num(r["n_efetivo_btc_oos"], 2),
            _fmt_num(r["dsr_n_efetivo"], 3),
        ]
        for idx_c, (w, val) in enumerate(zip(w_dsr, vals)):
            pdf.cell(w, 4.8, val, border=1, align="L" if idx_c == 0 else "R")
        pdf.ln()
    pdf.ln(3)

    # Regimes exploratórios
    pdf.set_font("DejaVu", "B", 7.8)
    pdf.cell(0, 5.5, "Extensão Exploratória — Desempenho por Regimes / Subperíodos (fora do veredito H1–H4)", new_x="LMARGIN", new_y="NEXT")
    w_reg = [38, 22, 22, 22, 22, 22, 22, 20]
    h_reg = ["Regime", "Ret. WF", "Ret. BTC", "Ret. VT40", "SR WF", "SR BTC", "SR VT40", "Exp. WF"]
    pdf.set_fill_color(225, 232, 242)
    for w, h in zip(w_reg, h_reg):
        pdf.cell(w, 5.0, h, border=1, align="C", fill=True)
    pdf.ln()
    pdf.set_font("DejaVu", "", 7.5)
    for _, r in df_regimes.iterrows():
        vals = [
            str(r["regime"]),
            _fmt_pct(r["ret_wf_liq"], 1),
            _fmt_pct(r["ret_btc_bh"], 1),
            _fmt_pct(r["ret_btc_vt40"], 1),
            _fmt_num(r["sharpe_wf_liq"], 2),
            _fmt_num(r["sharpe_btc_bh"], 2),
            _fmt_num(r["sharpe_btc_vt40"], 2),
            _fmt_pct(r["exp_media_wf"], 1),
        ]
        for idx_c, (w, val) in enumerate(zip(w_reg, vals)):
            pdf.cell(w, 4.8, val, border=1, align="L" if idx_c == 0 else "R")
        pdf.ln()
    pdf.ln(3)

    # Bootstrap das candidatas
    pdf.set_font("DejaVu", "B", 7.8)
    pdf.cell(0, 5.5, "Bootstrap Estacionário Pareado (B = 10.000, semente 42) — Diferenças de Sharpe anualizado", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 7.4)
    for k, b in res_e7["bootstrap_comparacoes"].items():
        pdf.cell(
            0, 4.4,
            f"• {k}: diff = {b['diff_observada']:+.3f} | IC90% = [{b['ic90'][0]:+.3f}; {b['ic90'][1]:+.3f}] | IC95% = [{b['ic95'][0]:+.3f}; {b['ic95'][1]:+.3f}] | bloco médio = {b['b_medio']:.1f} pregões",
            new_x="LMARGIN", new_y="NEXT",
        )

    # --- 7. Limitações e Critério de Paper Trading ---
    pdf.secao("7. Limitações Declaradas e Critério de Paper Trading")
    pdf.paragrafo(
        "Limitações obrigatórias desta pesquisa: (1) histórico curto (apenas ~8,7 anos no OOS), gerando baixo poder estatístico "
        "para distinguir diferenças de Sharpe de 0,10–0,25; (2) testes não totalmente cegos, pois o comportamento passado do Bitcoin "
        "já é amplamente conhecido pela literatura e pelo pesquisador; (3) impostos sobre ganho de capital, taxas de custódia/funding "
        "e impacto de mercado/liquidez não são modelados além do custo linear fixo de 0,15% one-way; (4) descasamento entre o horário "
        "de fechamento diário UTC do BTC e o fechamento de Nova York do S&P 500, além de potencial mascaramento de drawdowns intrasemana "
        "ao usar datas de pregão (ainda que o drawdown diário real do BTC/estratégia também tenha sido reportado); e (5) sensibilidade "
        "expressiva ao atraso operacional (lag=2 reduz o Sharpe principal de 0,567 para 0,308)."
    )
    pdf.paragrafo(
        "Critério de Paper Trading (Etapa 9): o modelo principal WF_Principal_VT40_015 (Sharpe 0,567) NÃO superou os três benchmarks "
        "no mesmo período (BTC B&H 0,636; S&P 500 TR 0,661; BTC VT40 0,532). Entre as variantes secundárias elegíveis em BTC, "
        "duas passaram numericamente: WF_CruzamentoPuro_VT40_015 (Sharpe 0,766; +0,235 vs. VT40) e Ensemble_30Pares_VT40_015 "
        "(Sharpe 0,695; +0,163 vs. VT40). Seguindo a regra congelada em especificacao.md, a Etapa 9 deve gerar o módulo paper_trading/ "
        "para WF_CruzamentoPuro_VT40_015 — explicitamente marcado como EXPLORATÓRIA — ressaltando que sua vantagem sobre todos os "
        "benchmarks NÃO é estatisticamente significativa (todos os IC 90% cruzam zero e DSR(N=81) = 0,641) e que não há superação "
        "estatística comprovada sobre exposição constante."
    )

    # --- 8. Conclusão ---
    pdf.secao("8. Conclusão")
    pdf.paragrafo(
        "Os dados de 2015 a 2026 não sustentam a afirmação de que um modelo walk-forward de tendência com médias móveis simples "
        "e confirmação de direção gere alfa líquido estatisticamente significativo sobre o Bitcoin fora da amostra (H1 rejeitada, "
        "p = 0,359). Embora a estratégia reduza a volatilidade e supere com folga ficar em caixa (SPA vs. DTB3: p = 0,012) e "
        "mostre direção positiva consistente do alfa entre os 30 pares (H3 aprovada: 26/30), seu drawdown máximo permanece superior "
        "ao de uma carteira estática de mesma exposição média rebalanceada (H2 rejeitada) e a confirmação de direção não agregou valor "
        "frente ao cruzamento puro (H4 rejeitada). O próximo passo honesto e disciplinado é acompanhar WF_CruzamentoPuro_VT40_015 "
        "exclusivamente em paper trading exploratório, sem capital real."
    )

    pdf.output(str(PDF_PATH))


def main() -> None:
    OUT_E8.mkdir(parents=True, exist_ok=True)
    btc = carregar_serie("BTC-USD")["Close"].loc[:DATA_FIM]
    sp500 = carregar_serie("^SP500TR")["Close"].loc[:DATA_FIM]
    dtb3 = carregar_serie("DTB3")
    rf_diario = converter_dtb3_diario(dtb3, btc.index)
    datas_oos_sp = sp500.index[(sp500.index >= INICIO_OOS) & (sp500.index <= DATA_FIM)]

    df_wf = pd.read_csv(OUT_E5 / "wf_principal_diario.csv", parse_dates=["Date"], index_col="Date")
    df_trades = pd.read_csv(OUT_E5 / "wf_principal_trades.csv")
    df_janelas = pd.read_csv(OUT_E5 / "wf_principal_janelas.csv")
    df_bench = pd.read_csv(OUT_E5 / "benchmarks_diario.csv", parse_dates=["Date"], index_col="Date")
    df_met_e5 = pd.read_csv(OUT_E5 / "metricas_etapa5.csv")
    res_e5 = json.loads((OUT_E5 / "resumo_etapa5.json").read_text(encoding="utf-8"))

    df_reg = pd.read_csv("registro_de_testes.csv")
    df_regimes = pd.read_csv(OUT_E6 / "regimes_exploratorio.csv")

    res_e7 = json.loads((OUT_E7 / "resumo_etapa7.json").read_text(encoding="utf-8"))
    df_nw = pd.read_csv(OUT_E7 / "regressao_newey_west_variantes.csv")
    df_dsr = pd.read_csv(OUT_E7 / "dsr_resultados.csv")
    mat_sr = pd.read_csv(OUT_E7 / "matriz_sharpe_oos.csv", index_col=0)
    mat_alfa = pd.read_csv(OUT_E7 / "matriz_alfa_oos.csv", index_col=0)
    audit_manifest = json.loads(Path("data/raw/audit_manifest.json").read_text(encoding="utf-8"))

    # Tabela única: benchmarks + todas as variantes não-par-fixo
    bench_only = df_met_e5.loc[df_met_e5["nome"] != "WF_Principal_VT40_015"].copy()
    bench_only["categoria"] = "benchmark"
    bench_only["concorre_paper_trading"] = False
    var_only = df_reg.loc[~df_reg["categoria"].isin(["par_fixo_oos", "par_fixo_full"])].copy()
    df_tabela_unica = pd.concat([var_only, bench_only], ignore_index=True)
    df_tabela_unica.to_csv(OUT_E8 / "tabela_unica_metricas.csv", index=False)

    paths_fig = _gerar_figuras(
        btc, sp500, rf_diario, datas_oos_sp,
        df_wf, df_trades, df_janelas, df_bench,
        df_met_e5, df_reg, mat_sr, mat_alfa,
    )
    _construir_pdf(
        paths_fig, df_tabela_unica, df_janelas,
        res_e5, res_e7, df_nw, df_dsr, df_regimes, audit_manifest,
    )

    print(f"PDF gerado: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")
    for k, p in paths_fig.items():
        print(f"  {k}: {p} ({p.stat().st_size / 1024:.1f} KB)")
    print(f"Tabela única salva em: {OUT_E8 / 'tabela_unica_metricas.csv'} ({len(df_tabela_unica)} linhas)")


if __name__ == "__main__":
    main()
