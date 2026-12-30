"""Testes do módulo src.dados (sem chamadas reais de rede)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src import dados


def test_ultimo_dia_utc_fechado():
    ref = pd.Timestamp("2026-12-30 01:34:00+00:00")
    assert dados.ultimo_dia_utc_fechado(ref) == pd.Timestamp("2026-12-29")

    ref_naive = pd.Timestamp("2026-12-29 23:59:59")
    assert dados.ultimo_dia_utc_fechado(ref_naive) == pd.Timestamp("2026-12-28")


def test_converter_dtb3_diario_ffill_e_negativo():
    idx_rf = pd.DatetimeIndex(["2020-03-25", "2020-03-27"])
    dtb3 = pd.DataFrame({"DTB3": [-0.04, 0.05]}, index=idx_rf)
    cal = pd.date_range("2020-03-25", "2020-03-29", freq="D")

    rf = dados.converter_dtb3_diario(dtb3, cal)
    assert np.isclose(rf.loc["2020-03-25"], -0.04 / 100.0 / 365.0)
    assert np.isclose(rf.loc["2020-03-26"], -0.04 / 100.0 / 365.0)  # ffill
    assert np.isclose(rf.loc["2020-03-29"], 0.05 / 100.0 / 365.0)  # fim de semana


def test_converter_dtb3_diario_falha_sem_historico_inicial():
    dtb3 = pd.DataFrame({"DTB3": [1.0]}, index=pd.DatetimeIndex(["2020-01-05"]))
    cal = pd.date_range("2020-01-01", "2020-01-06", freq="D")
    with pytest.raises(ValueError, match="sem valor"):
        dados.converter_dtb3_diario(dtb3, cal)


def test_compor_no_calendario_exato():
    # Dias: 01 (0%), 02 (+10%), 03 (+20%), 04 (-10%), 05 (+5%)
    idx = pd.date_range("2020-01-01", "2020-01-05", freq="D")
    rets = pd.Series([0.0, 0.10, 0.20, -0.10, 0.05], index=idx, name="r")
    alvo = pd.DatetimeIndex(["2020-01-01", "2020-01-03", "2020-01-05"])

    comp = dados.compor_no_calendario(rets, alvo)
    assert len(comp) == 2
    assert np.isclose(comp.loc["2020-01-03"], 1.10 * 1.20 - 1.0)
    assert np.isclose(comp.loc["2020-01-05"], 0.90 * 1.05 - 1.0)


def test_compor_no_calendario_erros():
    idx = pd.date_range("2020-01-01", "2020-01-03", freq="D")
    with pytest.raises(ValueError, match="2 datas"):
        dados.compor_no_calendario(pd.Series([0.0, 0.01, 0.02], index=idx), idx[:1])
    with pytest.raises(ValueError, match="NaNs"):
        dados.compor_no_calendario(pd.Series([0.0, np.nan, 0.02], index=idx), idx)
    with pytest.raises(ValueError, match="cobertura"):
        dados.compor_no_calendario(
            pd.Series([0.0, 0.01, 0.02], index=idx),
            pd.DatetimeIndex(["2020-01-01", "2020-01-10"]),
        )


def test_data_inicial_indicadores():
    idx = pd.date_range("2020-01-01", periods=210, freq="D")
    precos = pd.Series(np.linspace(100, 200, 210), index=idx)
    # MM200 primeiro válido em índice 199; direção 3d válida em índice 202.
    assert dados.data_inicial_indicadores(precos, mml_max=200, lag_direcao=3) == idx[202]


def test_auditar_serie_detecta_anomalias():
    idx = pd.DatetimeIndex(["2020-01-01", "2020-01-01", "2020-01-03", "2020-01-04"])
    df = pd.DataFrame(
        {
            "Open": [100, 100, 100, 200],
            "High": [105, 105, 90, 210],
            "Low": [95, 95, 95, 190],  # High < Low em 2020-01-03
            "Close": [100, 100, 100, 200],  # salto +100% em 2020-01-04
        },
        index=idx,
    )
    res = dados.auditar_serie(df, "BTC-USD", tipo="preco", limiar_salto=0.30)
    assert res["duplicatas_indice"] == 1
    assert res["lacunas_dias_corridos"] == 1  # falta 2020-01-02
    assert res["high_menor_que_low"] == 1
    assert res["n_saltos_extremos"] == 1


def test_salvar_e_carregar_bruto(tmp_path):
    idx = pd.date_range("2020-01-01", periods=3, freq="D")
    df = pd.DataFrame({"Close": [10.0, 11.0, 12.0]}, index=idx)
    path, sha = dados.salvar_bruto(df, "BTC-USD", raw_dir=tmp_path)
    assert path.exists()
    assert len(sha) == 64

    lido = dados.carregar_serie("BTC-USD", raw_dir=tmp_path)
    assert lido.index.equals(idx)
    assert np.allclose(lido["Close"].to_numpy(), [10.0, 11.0, 12.0])


def test_baixar_fred_dtb3_mock(monkeypatch):
    mock_resp = MagicMock()
    mock_resp.text = "observation_date,DTB3\n2020-01-02,1.50\n2020-01-03,.\n2020-01-06,1.52\n"
    mock_resp.raise_for_status = lambda: None
    monkeypatch.setattr(dados.requests, "get", lambda *a, **k: mock_resp)

    df = dados.baixar_fred_dtb3("2020-01-01", "2020-01-10")
    assert len(df) == 3
    assert pd.isna(df.loc["2020-01-03", "DTB3"])
    assert np.isclose(df.loc["2020-01-06", "DTB3"], 1.52)


def test_baixar_yahoo_mock(monkeypatch):
    import yfinance as yf

    idx = pd.date_range("2020-01-01", periods=4, freq="D", tz="UTC")
    fake = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0], "High": 5.0, "Low": 0.5}, index=idx)
    monkeypatch.setattr(yf, "download", lambda *a, **k: fake)

    df = dados.baixar_yahoo("BTC-USD", "2020-01-01", "2020-01-03")
    assert len(df) == 3
    assert df.index.tz is None
    assert df.index[-1] == pd.Timestamp("2020-01-03")
