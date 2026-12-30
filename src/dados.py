"""Coleta, persistência, auditoria e alinhamento de séries de mercado.

Fronteira pública enxuta:
- coletar_e_auditar(): baixa dados públicos, salva CSVs brutos e gera auditoria.
- carregar_serie(): lê CSV bruto normalizado do disco.
- converter_dtb3_diario(): converte DTB3 anual (%) para taxa diária com ffill.
- compor_no_calendario(): compõe retornos diários entre datas de pregão.
- data_inicial_indicadores(): primeira data com MMl e direção de 3 dias válidos.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

TICKERS_CRIPTO: tuple[str, ...] = ("BTC-USD", "ETH-USD", "XRP-USD", "LTC-USD")
TICKER_SP500: str = "^SP500TR"
FRED_SERIES_DTB3: str = "DTB3"
FRED_CSV_URL: str = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"

DATA_INICIO_COLETA: str = "2014-09-01"
DATA_FIM_LIMITE: str = "2026-12-31"
RAW_DIR: Path = Path("data/raw")
MANIFEST_PATH: Path = RAW_DIR / "audit_manifest.json"


def ultimo_dia_utc_fechado(agora_utc: pd.Timestamp | None = None) -> pd.Timestamp:
    """Retorna a data (00:00 naive) do último candle diário UTC já fechado."""
    ref = pd.Timestamp.now(tz="UTC") if agora_utc is None else pd.Timestamp(agora_utc)
    if ref.tzinfo is None:
        ref = ref.tz_localize("UTC")
    else:
        ref = ref.tz_convert("UTC")
    return (ref.normalize() - pd.Timedelta(days=1)).tz_localize(None)


def _normalizar_indice_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    return out


def _nome_arquivo_serie(simbolo: str) -> str:
    return simbolo.replace("^", "IDX_").replace("-", "_").lower() + ".csv"


def baixar_yahoo(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Baixa OHLCV diário do Yahoo Finance via yfinance (sem ajuste automático)."""
    import yfinance as yf

    end_exclusivo = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download(
        ticker,
        start=start,
        end=end_exclusivo,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"Download vazio do Yahoo Finance para {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = _normalizar_indice_data(df)
    corte = pd.Timestamp(end)
    df = df.loc[df.index <= corte]
    if df.empty:
        raise RuntimeError(f"Sem candles fechados <= {end} para {ticker}.")
    return df


def baixar_fred_dtb3(start: str, end: str) -> pd.DataFrame:
    """Baixa série DTB3 (% a.a.) diretamente do CSV público do FRED."""
    resp = requests.get(FRED_CSV_URL, timeout=30)
    resp.raise_for_status()

    from io import StringIO

    df = pd.read_csv(StringIO(resp.text))
    col_data = df.columns[0]
    col_valor = df.columns[1]
    df[col_data] = pd.to_datetime(df[col_data])
    df[col_valor] = pd.to_numeric(df[col_valor], errors="coerce")
    df = df.rename(columns={col_data: "Date", col_valor: FRED_SERIES_DTB3})
    df = df.set_index("Date")
    df = _normalizar_indice_data(df)
    df = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    if df.empty:
        raise RuntimeError("Download vazio do FRED para DTB3.")
    return df


def salvar_bruto(df: pd.DataFrame, simbolo: str, raw_dir: Path = RAW_DIR) -> tuple[Path, str]:
    """Salva DataFrame bruto em CSV UTF-8 e retorna (caminho, sha256)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / _nome_arquivo_serie(simbolo)
    out = _normalizar_indice_data(df)
    out.to_csv(path, index=True, date_format="%Y-%m-%d")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, sha


def carregar_serie(simbolo: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Carrega série bruta do disco com índice datetime normalizado."""
    path = raw_dir / _nome_arquivo_serie(simbolo)
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return _normalizar_indice_data(df).sort_index()


def converter_dtb3_diario(
    dtb3_df: pd.DataFrame,
    calendario: pd.DatetimeIndex,
    coluna: str = FRED_SERIES_DTB3,
) -> pd.Series:
    """Converte DTB3 (% a.a.) em taxa diária (DTB3/100/365) com ffill no calendário."""
    serie = dtb3_df[coluna].sort_index()
    serie = serie[~serie.index.duplicated(keep="last")]
    uniao = serie.index.union(calendario).sort_values()
    preenchida = serie.reindex(uniao).ffill()
    diaria = preenchida.reindex(calendario) / 100.0 / 365.0
    diaria.name = "rf_diario"
    if diaria.isna().any():
        primeira_na = diaria[diaria.isna()].index[0].strftime("%Y-%m-%d")
        raise ValueError(f"DTB3 sem valor (nem anterior para ffill) em {primeira_na}.")
    return diaria


def compor_no_calendario(
    retornos_diarios: pd.Series,
    datas_alvo: pd.DatetimeIndex,
) -> pd.Series:
    """Compõe retornos diários entre datas consecutivas de `datas_alvo`.

    Para cada par (d_{i-1}, d_i), retorna prod_{d_{i-1} < t <= d_i} (1 + r_t) - 1.
    O primeiro elemento de `datas_alvo` é referência inicial e fica fora do resultado.
    """
    if len(datas_alvo) < 2:
        raise ValueError("São necessárias ao menos 2 datas para compor retornos.")

    r = retornos_diarios.sort_index()
    if r.isna().any():
        raise ValueError("Há NaNs nos retornos diários fornecidos para composição.")

    fator = (1.0 + r).cumprod()
    alinhado = fator.reindex(datas_alvo)
    if alinhado.isna().any():
        faltantes = alinhado[alinhado.isna()].index[:5].strftime("%Y-%m-%d").tolist()
        raise ValueError(f"Datas alvo sem cobertura de retornos acumulados: {faltantes}")

    compostos = alinhado.pct_change().iloc[1:]
    compostos.name = retornos_diarios.name
    return compostos


def data_inicial_indicadores(
    precos: pd.Series,
    mml_max: int = 200,
    lag_direcao: int = 3,
) -> pd.Timestamp:
    """Retorna a primeira data em que MMl_max e sua direção de `lag_direcao` dias existem."""
    s = precos.dropna().sort_index()
    mml = s.rolling(mml_max, min_periods=mml_max).mean()
    dl = mml - mml.shift(lag_direcao)
    validas = dl.dropna()
    if validas.empty:
        raise ValueError("Série curta demais para calcular indicadores.")
    return validas.index[0]


def _resumir_lacunas(idx: pd.DatetimeIndex, max_exemplos: int = 10) -> tuple[int, list[str]]:
    if len(idx) == 0:
        return 0, []
    completo = pd.date_range(idx.min(), idx.max(), freq="D")
    faltantes = completo.difference(idx)
    return int(len(faltantes)), [d.strftime("%Y-%m-%d") for d in faltantes[:max_exemplos]]


def auditar_serie(
    df: pd.DataFrame,
    simbolo: str,
    tipo: str,
    limiar_salto: float = 0.30,
) -> dict[str, Any]:
    """Audita integridade temporal, OHLC, duplicatas e saltos extremos."""
    idx_raw = df.index
    n_dup = int(idx_raw.duplicated().sum())
    df_clean = df[~idx_raw.duplicated(keep="last")].sort_index()

    coluna = FRED_SERIES_DTB3 if tipo == "taxa" else "Close"
    serie = pd.to_numeric(df_clean[coluna], errors="coerce")
    n_nan = int(serie.isna().sum())

    if tipo == "preco":
        n_nao_pos = int((serie <= 0).sum())
        n_lacunas, exemplos_lacunas = (
            _resumir_lacunas(df_clean.index) if simbolo in TICKERS_CRIPTO else (0, [])
        )
        ret = serie.pct_change()
        extremos = ret[ret.abs() > limiar_salto]
        saltos = [
            {"data": d.strftime("%Y-%m-%d"), "retorno_pct": round(float(v * 100), 2)}
            for d, v in extremos.sort_values(key=np.abs, ascending=False).head(15).items()
        ]
        n_high_lt_low = (
            int((df_clean["High"] < df_clean["Low"]).sum())
            if {"High", "Low"}.issubset(df_clean.columns)
            else 0
        )
        n_close_fora_hl = (
            int(((serie > df_clean["High"] * 1.0001) | (serie < df_clean["Low"] * 0.9999)).sum())
            if {"High", "Low"}.issubset(df_clean.columns)
            else 0
        )
        ind_inicio = None
        if simbolo in TICKERS_CRIPTO:
            try:
                ind_inicio = data_inicial_indicadores(serie).strftime("%Y-%m-%d")
            except ValueError:
                ind_inicio = None
        extra = {
            "precos_nao_positivos": n_nao_pos,
            "lacunas_dias_corridos": n_lacunas,
            "exemplos_lacunas": exemplos_lacunas,
            "high_menor_que_low": n_high_lt_low,
            "close_fora_hl": n_close_fora_hl,
            "limiar_salto_pct": round(limiar_salto * 100, 1),
            "n_saltos_extremos": int(len(extremos)),
            "maiores_saltos": saltos,
            "primeira_data_indicadores_completos": ind_inicio,
        }
    else:
        n_neg = int((serie < 0).sum())
        n_lacunas, _ = _resumir_lacunas(df_clean.index)
        nans_idx = serie[serie.isna()].index.strftime("%Y-%m-%d").tolist()
        extra = {
            "valores_negativos": n_neg,
            "min_pct_aa": round(float(serie.min()), 4) if serie.notna().any() else None,
            "max_pct_aa": round(float(serie.max()), 4) if serie.notna().any() else None,
            "dias_sem_cotacao_calendario": n_lacunas,
            "exemplos_nans_originais": nans_idx[:10],
        }

    return {
        "simbolo": simbolo,
        "tipo": tipo,
        "inicio": df_clean.index.min().strftime("%Y-%m-%d"),
        "fim": df_clean.index.max().strftime("%Y-%m-%d"),
        "n_linhas": int(len(df_clean)),
        "duplicatas_indice": n_dup,
        "nans_valor": n_nan,
        **extra,
    }


def coletar_e_auditar(
    raw_dir: Path = RAW_DIR,
    agora_utc: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Executa coleta completa, salva CSVs brutos e escreve `audit_manifest.json`."""
    ultimo_fechado = ultimo_dia_utc_fechado(agora_utc)
    data_fim = min(pd.Timestamp(DATA_FIM_LIMITE), ultimo_fechado).strftime("%Y-%m-%d")

    manifesto: dict[str, Any] = {
        "coletado_em_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "ultimo_candle_utc_fechado_esperado": data_fim,
        "data_inicio_solicitada": DATA_INICIO_COLETA,
        "series": {},
    }

    for ticker in TICKERS_CRIPTO:
        df = baixar_yahoo(ticker, DATA_INICIO_COLETA, data_fim)
        path, sha = salvar_bruto(df, ticker, raw_dir)
        info = auditar_serie(df, ticker, tipo="preco", limiar_salto=0.30)
        info["arquivo"] = path.as_posix()
        info["sha256"] = sha
        manifesto["series"][ticker] = info

    df_sp = baixar_yahoo(TICKER_SP500, DATA_INICIO_COLETA, data_fim)
    path_sp, sha_sp = salvar_bruto(df_sp, TICKER_SP500, raw_dir)
    info_sp = auditar_serie(df_sp, TICKER_SP500, tipo="preco", limiar_salto=0.08)
    info_sp["arquivo"] = path_sp.as_posix()
    info_sp["sha256"] = sha_sp
    manifesto["series"][TICKER_SP500] = info_sp

    df_rf = baixar_fred_dtb3(DATA_INICIO_COLETA, data_fim)
    path_rf, sha_rf = salvar_bruto(df_rf, FRED_SERIES_DTB3, raw_dir)
    info_rf = auditar_serie(df_rf, FRED_SERIES_DTB3, tipo="taxa")
    info_rf["arquivo"] = path_rf.as_posix()
    info_rf["sha256"] = sha_rf
    manifesto["series"][FRED_SERIES_DTB3] = info_rf

    out_path = raw_dir / "audit_manifest.json"
    out_path.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifesto


if __name__ == "__main__":
    resultado = coletar_e_auditar()
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
