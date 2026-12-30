"""Motor causal de backtest, drift, custos operacionais, walk-forward e variantes.

Convenção de tempo (ver especificacao.md):
- Decisão tomada com dados até o fechamento de `t` (índice `i`).
- Ordem executada no fechamento de `t + lag_execucao` (padrão 1 -> `t+1`),
  após o drift de preços do dia `t+1`, pagando `c * |w_alvo - w_atual|`.
- Novo peso `w_alvo` passa a render a partir de `t + lag_execucao + 1` (padrão `t+2`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

from src.dados import compor_no_calendario
from src.posicao import (
    JANELA_KELLY_DIAS,
    JANELA_VOL_DIAS,
    MIN_DIAS_KELLY,
    VOL_ALVO_PADRAO,
    calcular_vol_anualizada,
    peso_kelly_no_indice,
    peso_vol_targeting,
)
from src.sinais import (
    TipoMedia,
    aplicar_persistencia,
    atualizar_estado,
    calcular_sinais_brutos,
    gerar_grade_pares,
)

MetodoTamanho = Literal["vt", "fixo", "kelly"]
ParMedias = tuple[int, int]


@dataclass(frozen=True)
class ConfigBacktest:
    """Configuração imutável de simulação (compatível com backtest e paper trading)."""

    mmc: int = 10
    mml: int = 50
    tipo_media: TipoMedia = "sma"
    com_direcao: bool = True
    persistente_3d: bool = False
    intervalo_decisao: int = 3
    offset_ciclo: int = 0
    metodo_tamanho: MetodoTamanho = "vt"
    vol_alvo: float = VOL_ALVO_PADRAO
    janela_vol: int = JANELA_VOL_DIAS
    lambda_kelly: float = 0.25
    janela_kelly: int = JANELA_KELLY_DIAS
    min_dias_kelly: int = MIN_DIAS_KELLY
    custo_one_way: float = 0.0015
    lag_execucao: int = 1


def _mascara_ciclo(
    datas: pd.DatetimeIndex,
    data_ancora: pd.Timestamp,
    intervalo: int,
    offset: int,
) -> np.ndarray:
    dias_desde = (datas - data_ancora).days.to_numpy()
    return (dias_desde % intervalo) == (offset % intervalo)


def _preparar_direcao(
    precos: pd.Series,
    par: ParMedias,
    cfg: ConfigBacktest,
) -> pd.DataFrame:
    df_sig = calcular_sinais_brutos(
        precos,
        mmc=par[0],
        mml=par[1],
        tipo=cfg.tipo_media,
        com_direcao=cfg.com_direcao,
    )
    if cfg.persistente_3d:
        df_sig = df_sig.assign(direcao=aplicar_persistencia(df_sig["direcao"], dias=3))
    return df_sig


def _simular_investido_100pct(
    precos: pd.Series,
    par: ParMedias,
    cfg: ConfigBacktest,
    data_ancora: pd.Timestamp,
    inicio: pd.Timestamp,
    fim: pd.Timestamp,
) -> pd.Series:
    """Retorna série binária (0/1) de exposição efetiva da regra do par em 100%."""
    datas = precos.index
    df_sig = _preparar_direcao(precos, par, cfg)
    direcao_arr = df_sig["direcao"].to_numpy(dtype=float)
    em_ciclo = _mascara_ciclo(datas, data_ancora, cfg.intervalo_decisao, cfg.offset_ciclo)

    i_ini = int(datas.searchsorted(inicio, side="left"))
    i_fim = int(datas.searchsorted(fim, side="right")) - 1

    investido = np.zeros(len(datas), dtype=np.int8)
    estado = 0
    w_ativo = 0
    ordens: dict[int, int] = {}

    for i in range(i_ini, i_fim + 1):
        investido[i] = w_ativo

        if em_ciclo[i] and np.isfinite(direcao_arr[i]):
            if cfg.persistente_3d:
                novo_estado = atualizar_estado(estado, direcao_arr[i])
                if novo_estado != estado:
                    estado = novo_estado
                    ordens[i + cfg.lag_execucao] = estado
            else:
                estado = atualizar_estado(estado, direcao_arr[i])
                ordens[i + cfg.lag_execucao] = estado
        elif cfg.persistente_3d and np.isfinite(direcao_arr[i]):
            novo_estado = atualizar_estado(estado, direcao_arr[i])
            if novo_estado != estado:
                estado = novo_estado
                ordens[i + cfg.lag_execucao] = estado

        if i in ordens:
            w_ativo = ordens.pop(i)

    return pd.Series(investido, index=datas, name="investido_100pct")


def _peso_alvo_escalar(
    estado: int,
    i: int,
    cfg: ConfigBacktest,
    pesos_vt_arr: np.ndarray,
    rets_arr: np.ndarray,
    rf_arr: np.ndarray,
    investido_100_arr: np.ndarray | None,
) -> float:
    if estado == 0:
        return 0.0
    if cfg.metodo_tamanho == "fixo":
        return 1.0
    if cfg.metodo_tamanho == "vt":
        return float(pesos_vt_arr[i])
    if cfg.metodo_tamanho == "kelly":
        if investido_100_arr is None:
            raise ValueError("Série 100% necessária para dimensionamento Kelly.")
        return peso_kelly_no_indice(
            retornos_arr=rets_arr,
            rf_arr=rf_arr,
            investido_100pct_arr=investido_100_arr,
            idx=i,
            lambda_kelly=cfg.lambda_kelly,
            janela=cfg.janela_kelly,
            min_dias_comprados=cfg.min_dias_kelly,
        )
    raise ValueError(f"Método de tamanho inválido: {cfg.metodo_tamanho!r}.")


def _rodar_loop_execucao(
    datas: pd.DatetimeIndex,
    rets_arr: np.ndarray,
    rf_arr: np.ndarray,
    decisoes_peso: dict[int, float] | None,
    agenda_pares: dict[int, ParMedias] | None,
    sinais_por_par: dict[ParMedias, np.ndarray],
    investido_100_por_par: dict[ParMedias, np.ndarray] | None,
    pesos_vt_arr: np.ndarray,
    cfg: ConfigBacktest,
    data_ancora: pd.Timestamp,
    inicio: pd.Timestamp,
    fim: pd.Timestamp,
    estado_inicial: int = 0,
    peso_inicial: float = 0.0,
    sem_sinal: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Núcleo único de execução com drift exato, custo sobre |Δw| e log de ordens."""
    i_ini = int(datas.searchsorted(inicio, side="left"))
    i_fim = int(datas.searchsorted(fim, side="right")) - 1
    if i_ini > i_fim:
        raise ValueError("Intervalo de simulação vazio.")

    em_ciclo = _mascara_ciclo(datas, data_ancora, cfg.intervalo_decisao, cfg.offset_ciclo)
    n_out = i_fim - i_ini + 1

    ret_bruto = np.zeros(n_out, dtype=float)
    ret_liq = np.zeros(n_out, dtype=float)
    peso_inicio_dia = np.zeros(n_out, dtype=float)
    peso_fim_dia = np.zeros(n_out, dtype=float)
    estado_arr = np.zeros(n_out, dtype=np.int8)
    turnover_arr = np.zeros(n_out, dtype=float)
    custo_arr = np.zeros(n_out, dtype=float)
    trades: list[dict] = []

    estado = estado_inicial
    w_prev = float(peso_inicial)
    estado_exec = 1 if w_prev > 0.0 else estado_inicial
    ultimo_rebal_idx: int | None = None
    # Fila de ordens: i_exec -> (data_decisao, estado_alvo, w_alvo, par)
    ordens: dict[int, tuple[pd.Timestamp, int, float, ParMedias | None]] = {}

    for i in range(i_ini, i_fim + 1):
        k = i - i_ini
        r_ativo = float(rets_arr[i]) if np.isfinite(rets_arr[i]) else 0.0
        r_rf = float(rf_arr[i])

        # 1. Rendimento bruto do dia `i` usando peso herdado de `i-1`.
        peso_inicio_dia[k] = w_prev
        rb = w_prev * r_ativo + (1.0 - w_prev) * r_rf
        ret_bruto[k] = rb

        # 2. Drift de peso até o fechamento de `i`.
        fator_total = 1.0 + rb
        w_atual = (w_prev * (1.0 + r_ativo)) / fator_total if fator_total > 0.0 else 0.0

        # 3. Execução de ordem agendada para o fechamento de `i` (decidida em i - lag).
        custo_dia = 0.0
        giro_dia = 0.0
        if i in ordens:
            data_dec, novo_estado_exec, w_alvo, par_ord = ordens.pop(i)
            delta_w = w_alvo - w_atual
            giro_dia = abs(delta_w)
            custo_dia = cfg.custo_one_way * giro_dia
            troca_estado = novo_estado_exec != estado_exec

            trades.append(
                {
                    "data_decisao": data_dec,
                    "data_execucao": datas[i],
                    "par": f"{par_ord[0]}/{par_ord[1]}" if par_ord else "NA",
                    "estado_antes": estado_exec,
                    "estado_depois": novo_estado_exec,
                    "troca_estado": troca_estado,
                    "w_antes_drift": w_prev,
                    "w_atual_pos_drift": w_atual,
                    "w_alvo": w_alvo,
                    "delta_w": delta_w,
                    "custo": custo_dia,
                }
            )
            estado_exec = novo_estado_exec
            w_prev = w_alvo
        else:
            w_prev = w_atual

        ret_liq[k] = (1.0 + rb) * (1.0 - custo_dia) - 1.0
        peso_fim_dia[k] = w_prev
        estado_arr[k] = estado_exec
        turnover_arr[k] = giro_dia
        custo_arr[k] = custo_dia

        # 4. Decisão no fechamento de `i` para execução em `i + lag_execucao`.
        i_exec = i + cfg.lag_execucao
        if i_exec > i_fim:
            continue

        if decisoes_peso is not None:
            if i in decisoes_peso:
                w_alvo_dec = float(decisoes_peso[i])
                st_dec = 1 if w_alvo_dec > 0.0 else 0
                ordens[i_exec] = (datas[i], st_dec, w_alvo_dec, None)
            continue

        if sem_sinal:
            if em_ciclo[i]:
                estado = 1
                w_t = float(pesos_vt_arr[i])
                ordens[i_exec] = (datas[i], 1, w_t, None)
            continue

        par_atual = agenda_pares[i] if agenda_pares is not None else (cfg.mmc, cfg.mml)
        sig_val = sinais_por_par[par_atual][i]
        inv_100 = investido_100_por_par[par_atual] if investido_100_por_par is not None else None

        if cfg.persistente_3d:
            novo_estado = atualizar_estado(estado, sig_val) if np.isfinite(sig_val) else estado
            trocou = novo_estado != estado
            deve_rebal = (
                novo_estado == 1
                and (ultimo_rebal_idx is None or (i - ultimo_rebal_idx) >= cfg.intervalo_decisao)
            )
            if trocou or deve_rebal:
                estado = novo_estado
                w_t = _peso_alvo_escalar(estado, i, cfg, pesos_vt_arr, rets_arr, rf_arr, inv_100)
                ordens[i_exec] = (datas[i], estado, w_t, par_atual)
                ultimo_rebal_idx = i if estado == 1 else None
        elif em_ciclo[i]:
            if np.isfinite(sig_val):
                estado = atualizar_estado(estado, sig_val)
            w_t = _peso_alvo_escalar(estado, i, cfg, pesos_vt_arr, rets_arr, rf_arr, inv_100)
            ordens[i_exec] = (datas[i], estado, w_t, par_atual)

    idx_out = datas[i_ini : i_fim + 1]
    df_diario = pd.DataFrame(
        {
            "ret_bruto": ret_bruto,
            "ret_liq": ret_liq,
            "peso_inicio": peso_inicio_dia,
            "peso_fim": peso_fim_dia,
            "estado": estado_arr,
            "turnover": turnover_arr,
            "custo": custo_arr,
        },
        index=idx_out,
    )
    cols_trade = [
        "data_decisao",
        "data_execucao",
        "par",
        "estado_antes",
        "estado_depois",
        "troca_estado",
        "w_antes_drift",
        "w_atual_pos_drift",
        "w_alvo",
        "delta_w",
        "custo",
    ]
    df_trades = pd.DataFrame(trades, columns=cols_trade)
    return df_diario, df_trades


def simular_par(
    precos: pd.Series,
    rf_diario: pd.Series,
    config: ConfigBacktest,
    inicio: pd.Timestamp | None = None,
    fim: pd.Timestamp | None = None,
    data_ancora: pd.Timestamp | None = None,
    estado_inicial: int = 0,
    peso_inicial: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simula um único par (MMc, MMl) com execução causal, drift e custos."""
    precos = precos.sort_index()
    rf = rf_diario.reindex(precos.index)
    if rf.isna().any():
        raise ValueError("rf_diario não cobre todo o calendário de precos.")

    rets = precos.pct_change()
    vol_anual = calcular_vol_anualizada(rets, janela=config.janela_vol)
    pesos_vt = peso_vol_targeting(vol_anual, vol_alvo=config.vol_alvo)

    par = (config.mmc, config.mml)
    df_sig = _preparar_direcao(precos, par, config)
    ancora = (
        df_sig["direcao"].first_valid_index() if data_ancora is None else pd.Timestamp(data_ancora)
    )
    if ancora is None:
        raise ValueError("Série insuficiente para gerar sinais válidos.")

    d_ini = ancora if inicio is None else pd.Timestamp(inicio)
    d_fim = precos.index[-1] if fim is None else pd.Timestamp(fim)

    inv_100_map: dict[ParMedias, np.ndarray] | None = None
    if config.metodo_tamanho == "kelly":
        inv_s = _simular_investido_100pct(precos, par, config, ancora, precos.index[0], d_fim)
        inv_100_map = {par: inv_s.to_numpy(dtype=np.int8)}

    return _rodar_loop_execucao(
        datas=precos.index,
        rets_arr=rets.to_numpy(dtype=float),
        rf_arr=rf.to_numpy(dtype=float),
        decisoes_peso=None,
        agenda_pares=None,
        sinais_por_par={par: df_sig["direcao"].to_numpy(dtype=float)},
        investido_100_por_par=inv_100_map,
        pesos_vt_arr=pesos_vt.to_numpy(dtype=float),
        cfg=config,
        data_ancora=ancora,
        inicio=d_ini,
        fim=d_fim,
        estado_inicial=estado_inicial,
        peso_inicial=peso_inicial,
    )


def simular_btc_vt_sem_sinal(
    precos: pd.Series,
    rf_diario: pd.Series,
    inicio: pd.Timestamp,
    data_ancora: pd.Timestamp,
    fim: pd.Timestamp | None = None,
    vol_alvo: float = VOL_ALVO_PADRAO,
    custo_one_way: float = 0.0015,
    intervalo_decisao: int = 3,
    offset_ciclo: int = 0,
    lag_execucao: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benchmark BTC com volatility targeting 40% sem sinal de tendência."""
    precos = precos.sort_index()
    rf = rf_diario.reindex(precos.index)
    rets = precos.pct_change()
    vol_anual = calcular_vol_anualizada(rets, janela=JANELA_VOL_DIAS)
    pesos_vt = peso_vol_targeting(vol_anual, vol_alvo=vol_alvo)
    cfg = ConfigBacktest(
        vol_alvo=vol_alvo,
        custo_one_way=custo_one_way,
        intervalo_decisao=intervalo_decisao,
        offset_ciclo=offset_ciclo,
        lag_execucao=lag_execucao,
    )
    d_fim = precos.index[-1] if fim is None else pd.Timestamp(fim)
    return _rodar_loop_execucao(
        datas=precos.index,
        rets_arr=rets.to_numpy(dtype=float),
        rf_arr=rf.to_numpy(dtype=float),
        decisoes_peso=None,
        agenda_pares=None,
        sinais_por_par={},
        investido_100_por_par=None,
        pesos_vt_arr=pesos_vt.to_numpy(dtype=float),
        cfg=cfg,
        data_ancora=pd.Timestamp(data_ancora),
        inicio=pd.Timestamp(inicio),
        fim=d_fim,
        sem_sinal=True,
    )


def _sharpe_sp500_janela(
    ret_diario: pd.Series,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
    inicio: pd.Timestamp,
    fim: pd.Timestamp,
) -> float:
    datas_jan = datas_sp500[(datas_sp500 >= inicio) & (datas_sp500 <= fim)]
    if len(datas_jan) < 3:
        return 0.0
    r_sp = compor_no_calendario(ret_diario, datas_jan)
    rf_sp = compor_no_calendario(rf_diario.reindex(ret_diario.index), datas_jan)
    excesso = r_sp - rf_sp
    std = float(excesso.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return 0.0
    return float(excesso.mean() / std * np.sqrt(252.0))


def datas_troca_anuais(
    data_inicio_oos: pd.Timestamp,
    data_fim: pd.Timestamp,
) -> list[pd.Timestamp]:
    """Gera datas de troca no aniversário exato de `data_inicio_oos` até `data_fim`."""
    datas: list[pd.Timestamp] = []
    ano = data_inicio_oos.year
    while True:
        try:
            d = pd.Timestamp(year=ano, month=data_inicio_oos.month, day=data_inicio_oos.day)
        except ValueError:
            d = pd.Timestamp(year=ano, month=data_inicio_oos.month, day=28)
        if d > data_fim:
            break
        datas.append(d)
        ano += 1
    return datas


def selecionar_melhor_par(
    precos: pd.Series,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
    inicio_treino: pd.Timestamp,
    fim_treino: pd.Timestamp,
    config_base: ConfigBacktest,
    data_ancora: pd.Timestamp,
    pares: list[ParMedias] | None = None,
) -> tuple[ParMedias, float, pd.DataFrame]:
    """Escolhe o par de maior Sharpe líquido começando em caixa na janela de treino.

    A truncagem explícita `<= fim_treino` impede qualquer vazamento futuro.
    Desempate exato: maior MMl, persistindo maior MMc.
    """
    pares_usar = gerar_grade_pares() if pares is None else pares
    precos_tr = precos.loc[:fim_treino]
    rf_tr = rf_diario.loc[:fim_treino]

    resultados: list[dict] = []
    for mmc, mml in pares_usar:
        cfg_p = replace(config_base, mmc=mmc, mml=mml)
        df_diario, _ = simular_par(
            precos=precos_tr,
            rf_diario=rf_tr,
            config=cfg_p,
            inicio=inicio_treino,
            fim=fim_treino,
            data_ancora=data_ancora,
            estado_inicial=0,
            peso_inicial=0.0,
        )
        # Se ficou 100% em caixa na janela, Sharpe definido como 0.
        if (df_diario["estado"] == 0).all() and (df_diario["peso_inicio"] == 0.0).all():
            sr = 0.0
        else:
            sr = _sharpe_sp500_janela(
                df_diario["ret_liq"], rf_tr, datas_sp500, inicio_treino, fim_treino
            )
        resultados.append({"mmc": mmc, "mml": mml, "sharpe_treino": sr})

    tabela = pd.DataFrame(resultados).sort_values(
        by=["sharpe_treino", "mml", "mmc"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    melhor = tabela.iloc[0]
    return (int(melhor["mmc"]), int(melhor["mml"])), float(melhor["sharpe_treino"]), tabela


def _construir_agenda_pares(
    datas: pd.DatetimeIndex,
    janelas_selecao: pd.DataFrame,
    fim: pd.Timestamp,
) -> dict[int, ParMedias]:
    agenda: dict[int, ParMedias] = {}
    for _, row in janelas_selecao.iterrows():
        d_ini = pd.Timestamp(row["oos_inicio"])
        d_fim = min(pd.Timestamp(row["oos_fim"]), fim)
        par = (int(row["mmc"]), int(row["mml"]))
        i_ini = int(datas.searchsorted(d_ini, side="left"))
        i_fim = int(datas.searchsorted(d_fim, side="right")) - 1
        for i in range(i_ini, i_fim + 1):
            agenda[i] = par
    return agenda


def executar_walk_forward(
    precos: pd.Series,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
    inicio_treino_inicial: pd.Timestamp,
    data_inicio_oos: pd.Timestamp,
    data_fim: pd.Timestamp,
    config_base: ConfigBacktest,
    anos_treino: int = 3,
    pares: list[ParMedias] | None = None,
) -> dict:
    """Executa walk-forward móvel com herança real de estado/peso nas trocas anuais."""
    precos = precos.sort_index().loc[:data_fim]
    rf = rf_diario.reindex(precos.index)
    rets = precos.pct_change()
    vol_anual = calcular_vol_anualizada(rets, janela=config_base.janela_vol)
    pesos_vt = peso_vol_targeting(vol_anual, vol_alvo=config_base.vol_alvo)

    trocas = datas_troca_anuais(data_inicio_oos, data_fim)
    linhas_janelas: list[dict] = []
    tabelas_treino: list[pd.DataFrame] = []

    for idx_j, d_oos_ini in enumerate(trocas):
        d_oos_fim = (
            trocas[idx_j + 1] - pd.Timedelta(days=1)
            if idx_j + 1 < len(trocas)
            else data_fim
        )
        d_tr_fim = d_oos_ini - pd.Timedelta(days=1)
        d_tr_ini = d_oos_ini - pd.DateOffset(years=anos_treino)

        par_esc, sr_tr, tab_tr = selecionar_melhor_par(
            precos=precos,
            rf_diario=rf,
            datas_sp500=datas_sp500,
            inicio_treino=d_tr_ini,
            fim_treino=d_tr_fim,
            config_base=config_base,
            data_ancora=inicio_treino_inicial,
            pares=pares,
        )
        tab_tr = tab_tr.assign(janela=idx_j + 1, treino_inicio=d_tr_ini, treino_fim=d_tr_fim)
        tabelas_treino.append(tab_tr)
        linhas_janelas.append(
            {
                "janela": idx_j + 1,
                "treino_inicio": d_tr_ini,
                "treino_fim": d_tr_fim,
                "oos_inicio": d_oos_ini,
                "oos_fim": d_oos_fim,
                "mmc": par_esc[0],
                "mml": par_esc[1],
                "sharpe_treino": sr_tr,
            }
        )

    df_janelas = pd.DataFrame(linhas_janelas)
    agenda = _construir_agenda_pares(precos.index, df_janelas, data_fim)
    pares_usados = sorted(set(agenda.values()))

    sinais_map = {
        p: _preparar_direcao(precos, p, config_base)["direcao"].to_numpy(dtype=float)
        for p in pares_usados
    }
    inv_100_map: dict[ParMedias, np.ndarray] | None = None
    if config_base.metodo_tamanho == "kelly":
        inv_100_map = {
            p: _simular_investido_100pct(
                precos, p, config_base, inicio_treino_inicial, precos.index[0], data_fim
            ).to_numpy(dtype=np.int8)
            for p in pares_usados
        }

    df_diario, df_trades = _rodar_loop_execucao(
        datas=precos.index,
        rets_arr=rets.to_numpy(dtype=float),
        rf_arr=rf.to_numpy(dtype=float),
        decisoes_peso=None,
        agenda_pares=agenda,
        sinais_por_par=sinais_map,
        investido_100_por_par=inv_100_map,
        pesos_vt_arr=pesos_vt.to_numpy(dtype=float),
        cfg=config_base,
        data_ancora=inicio_treino_inicial,
        inicio=data_inicio_oos,
        fim=data_fim,
        estado_inicial=0,
        peso_inicial=0.0,
    )
    # Adiciona par ativo diário para gráfico 3 e auditoria.
    idx_oos = [precos.index.get_loc(d) for d in df_diario.index]
    df_diario["mmc_ativo"] = [agenda[i][0] for i in idx_oos]
    df_diario["mml_ativo"] = [agenda[i][1] for i in idx_oos]

    return {
        "diario": df_diario,
        "trades": df_trades,
        "janelas": df_janelas,
        "tabelas_treino": pd.concat(tabelas_treino, ignore_index=True),
    }


def executar_corte_fixo(
    precos: pd.Series,
    rf_diario: pd.Series,
    datas_sp500: pd.DatetimeIndex,
    inicio_treino: pd.Timestamp,
    fim_treino: pd.Timestamp,
    data_inicio_oos: pd.Timestamp,
    data_fim: pd.Timestamp,
    config_base: ConfigBacktest,
    pares: list[ParMedias] | None = None,
) -> dict:
    """Seleciona um único par no treino fixo e aplica em todo o OOS."""
    precos = precos.sort_index().loc[:data_fim]
    rf = rf_diario.reindex(precos.index)
    par_esc, sr_tr, tab_tr = selecionar_melhor_par(
        precos=precos,
        rf_diario=rf,
        datas_sp500=datas_sp500,
        inicio_treino=inicio_treino,
        fim_treino=fim_treino,
        config_base=config_base,
        data_ancora=inicio_treino,
        pares=pares,
    )
    cfg_oos = replace(config_base, mmc=par_esc[0], mml=par_esc[1])
    df_diario, df_trades = simular_par(
        precos=precos,
        rf_diario=rf,
        config=cfg_oos,
        inicio=data_inicio_oos,
        fim=data_fim,
        data_ancora=inicio_treino,
    )
    df_diario["mmc_ativo"] = par_esc[0]
    df_diario["mml_ativo"] = par_esc[1]
    return {
        "diario": df_diario,
        "trades": df_trades,
        "par": par_esc,
        "sharpe_treino": sr_tr,
        "tabela_treino": tab_tr,
    }


def executar_ensemble(
    precos: pd.Series,
    rf_diario: pd.Series,
    data_ancora: pd.Timestamp,
    data_inicio_oos: pd.Timestamp,
    data_fim: pd.Timestamp,
    config_base: ConfigBacktest,
    pares: list[ParMedias] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ensemble dos 30 pares com netting dos pesos alvo antes da execução e custo."""
    if config_base.metodo_tamanho not in ("vt", "fixo"):
        raise ValueError("executar_ensemble suporta apenas metodo_tamanho 'vt' ou 'fixo'.")
    precos = precos.sort_index().loc[:data_fim]
    rf = rf_diario.reindex(precos.index)
    rets = precos.pct_change()
    vol_anual = calcular_vol_anualizada(rets, janela=config_base.janela_vol)
    pesos_vt = peso_vol_targeting(vol_anual, vol_alvo=config_base.vol_alvo)
    pares_usar = gerar_grade_pares() if pares is None else pares

    datas = precos.index
    em_ciclo = _mascara_ciclo(datas, data_ancora, config_base.intervalo_decisao, config_base.offset_ciclo)
    i_ini = int(datas.searchsorted(data_inicio_oos, side="left"))
    i_fim = int(datas.searchsorted(data_fim, side="right")) - 1

    soma_pesos: dict[int, float] = {}
    for mmc, mml in pares_usar:
        sig_arr = _preparar_direcao(precos, (mmc, mml), config_base)["direcao"].to_numpy(dtype=float)
        vt_arr = pesos_vt.to_numpy(dtype=float)
        estado = 0
        for i in range(i_ini, i_fim + 1):
            if em_ciclo[i]:
                if np.isfinite(sig_arr[i]):
                    estado = atualizar_estado(estado, sig_arr[i])
                w_p = 0.0 if estado == 0 else (1.0 if config_base.metodo_tamanho == "fixo" else float(vt_arr[i]))
                soma_pesos[i] = soma_pesos.get(i, 0.0) + w_p

    decisoes_medias = {i: v / len(pares_usar) for i, v in soma_pesos.items()}
    return _rodar_loop_execucao(
        datas=datas,
        rets_arr=rets.to_numpy(dtype=float),
        rf_arr=rf.to_numpy(dtype=float),
        decisoes_peso=decisoes_medias,
        agenda_pares=None,
        sinais_por_par={},
        investido_100_por_par=None,
        pesos_vt_arr=pesos_vt.to_numpy(dtype=float),
        cfg=config_base,
        data_ancora=data_ancora,
        inicio=data_inicio_oos,
        fim=data_fim,
    )


def executar_altcoin_com_agenda(
    precos_alt: pd.Series,
    rf_diario: pd.Series,
    janelas_btc: pd.DataFrame,
    data_ancora: pd.Timestamp,
    inicio_oos_btc: pd.Timestamp,
    primeira_data_ind_alt: pd.Timestamp,
    data_fim: pd.Timestamp,
    config_base: ConfigBacktest,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica em altcoin a agenda de pares escolhida no BTC, sem reotimizar."""
    precos_alt = precos_alt.sort_index().loc[:data_fim]
    rf = rf_diario.reindex(precos_alt.index)
    rets = precos_alt.pct_change()
    vol_anual = calcular_vol_anualizada(rets, janela=config_base.janela_vol)
    pesos_vt = peso_vol_targeting(vol_anual, vol_alvo=config_base.vol_alvo)

    inicio_efetivo = max(inicio_oos_btc, primeira_data_ind_alt)
    agenda = _construir_agenda_pares(precos_alt.index, janelas_btc, data_fim)
    pares_usados = sorted(set(agenda.values()))
    sinais_map = {
        p: _preparar_direcao(precos_alt, p, config_base)["direcao"].to_numpy(dtype=float)
        for p in pares_usados
    }
    return _rodar_loop_execucao(
        datas=precos_alt.index,
        rets_arr=rets.to_numpy(dtype=float),
        rf_arr=rf.to_numpy(dtype=float),
        decisoes_peso=None,
        agenda_pares=agenda,
        sinais_por_par=sinais_map,
        investido_100_por_par=None,
        pesos_vt_arr=pesos_vt.to_numpy(dtype=float),
        cfg=config_base,
        data_ancora=data_ancora,
        inicio=inicio_efetivo,
        fim=data_fim,
        estado_inicial=0,
        peso_inicial=0.0,
    )
