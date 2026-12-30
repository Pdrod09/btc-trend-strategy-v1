"""Testes dos módulos src.sinais e src.posicao."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import posicao, sinais


def test_gerar_grade_pares_tem_30_pares_validos():
    pares = sinais.gerar_grade_pares()
    assert len(pares) == 30
    assert all(c < l for c, l in pares)
    assert len(set(pares)) == 30


def test_media_movel_sma_e_ema():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    precos = pd.Series(np.arange(1, 11, dtype=float), index=idx)

    sma = sinais.media_movel(precos, 3, tipo="sma")
    assert sma.iloc[:2].isna().all()
    assert np.isclose(sma.iloc[2], 2.0)
    assert np.isclose(sma.iloc[-1], 9.0)

    ema = sinais.media_movel(precos, 3, tipo="ema")
    ema_ref = precos.ewm(span=3, adjust=False, min_periods=3).mean()
    pd.testing.assert_series_equal(ema, ema_ref)

    with pytest.raises(ValueError):
        sinais.media_movel(precos, 0)
    with pytest.raises(ValueError):
        sinais.media_movel(precos, 3, tipo="wma")  # type: ignore[arg-type]


def test_sinais_direcao_e_empate_zero_mantem_estado():
    idx = pd.date_range("2020-01-01", periods=30, freq="D")
    # Preço constante -> MMc == MMl -> s = dc = dl = 0 -> mantém estado anterior.
    const = pd.Series(100.0, index=idx)
    df_c = sinais.calcular_sinais_brutos(const, 3, 5, com_direcao=True)
    validos = df_c["direcao"].dropna()
    assert (validos == 0.0).all()

    dec = pd.Series(True, index=validos.index)
    est_0 = sinais.simular_estados(validos, dec, estado_inicial=0)
    est_1 = sinais.simular_estados(validos, dec, estado_inicial=1)
    assert (est_0 == 0).all()
    assert (est_1 == 1).all()


def test_sinais_tendencia_alta_e_baixa():
    idx = pd.date_range("2020-01-01", periods=30, freq="D")
    alta = pd.Series(np.linspace(10, 100, 30), index=idx)
    df_a = sinais.calcular_sinais_brutos(alta, 3, 6, com_direcao=True)
    assert (df_a["direcao"].dropna() == 1.0).all()

    baixa = pd.Series(np.linspace(100, 10, 30), index=idx)
    df_b = sinais.calcular_sinais_brutos(baixa, 3, 6, com_direcao=True)
    assert (df_b["direcao"].dropna() == -1.0).all()

    df_puro = sinais.calcular_sinais_brutos(alta, 3, 6, com_direcao=False)
    assert (df_puro["direcao"].dropna() == 1.0).all()

    with pytest.raises(ValueError):
        sinais.calcular_sinais_brutos(alta, 10, 5)


def test_aplicar_persistencia_3_dias():
    idx = pd.date_range("2020-01-01", periods=8, freq="D")
    dir_s = pd.Series([1, 1, 0, 1, 1, 1, -1, -1], index=idx, dtype=float)
    p3 = sinais.aplicar_persistencia(dir_s, dias=3)
    assert pd.isna(p3.iloc[0]) and pd.isna(p3.iloc[1])
    assert p3.iloc[2] == 0.0
    assert p3.iloc[5] == 1.0  # 3 dias seguidos de +1 (idx 3,4,5)
    assert p3.iloc[6] == 0.0


def test_vol_targeting_e_extremos():
    idx = pd.date_range("2020-01-01", periods=40, freq="D")
    rets = pd.Series(np.linspace(-0.02, 0.02, 40), index=idx)
    vol = posicao.calcular_vol_anualizada(rets, janela=30, dias_ano=365)
    esperada = rets.iloc[-30:].std(ddof=1) * np.sqrt(365)
    assert np.isclose(vol.iloc[-1], esperada)

    # Cap em 1.0 quando vol baixa, escalonado quando vol alta, 0 quando 0/NaN
    assert posicao.peso_vol_targeting_escalar(0.20, vol_alvo=0.40) == 1.0
    assert np.isclose(posicao.peso_vol_targeting_escalar(0.80, vol_alvo=0.40), 0.5)
    assert posicao.peso_vol_targeting_escalar(0.0, vol_alvo=0.40) == 0.0
    assert posicao.peso_vol_targeting_escalar(np.nan, vol_alvo=0.40) == 0.0

    w_vec = posicao.peso_vol_targeting(pd.Series([0.0, np.nan, 0.2, 0.8]), vol_alvo=0.40)
    assert np.allclose(w_vec.to_numpy(), [0.0, 0.0, 1.0, 0.5])


def test_kelly_exato_e_minimo_dias():
    rng = np.random.default_rng(7)
    n = 400
    rets = rng.normal(loc=0.002, scale=0.02, size=n)
    rf = np.full(n, 0.0001)

    # Menos de 90 dias comprados -> 0.0
    inv_pouco = np.zeros(n, dtype=np.int8)
    inv_pouco[-89:] = 1
    assert posicao.peso_kelly_no_indice(rets, rf, inv_pouco, n - 1, lambda_kelly=0.25) == 0.0

    # Exatamente 120 dias comprados -> confere fórmula exata
    inv_ok = np.zeros(n, dtype=np.int8)
    inv_ok[250:370] = 1
    mu = float(np.mean(rets[250:370]))
    var = float(np.var(rets[250:370], ddof=1))
    r_m = float(np.mean(rf[250:370]))
    esperado = min(1.0, max(0.0, 0.25 * (mu - r_m) / var))
    obtido = posicao.peso_kelly_no_indice(rets, rf, inv_ok, n - 1, lambda_kelly=0.25)
    assert np.isclose(obtido, esperado, atol=1e-12)

    # Variância zero -> 0.0
    inv_all = np.ones(n, dtype=np.int8)
    assert posicao.peso_kelly_no_indice(np.full(n, 0.001), rf, inv_all, n - 1, 0.25) == 0.0
