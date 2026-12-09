"""Look-ahead-Bias und Data Leakage: aktive Gegenproben.

Der zentrale Test ist ``test_future_cannot_change_past``: alle Kurse ab einem
Zeitpunkt werden massiv veraendert; jedes Feature davor muss bitgleich
bleiben. Jede Form von Zentrierung, Rueckwaerts-Fuellen oder negativem Shift
faellt dadurch auf.
"""
import numpy as np
import pandas as pd
import pytest

from rlmt5 import indicators as ind
from rlmt5.config import Config
from rlmt5.features import FeatureScaler, active_features, compute_features, valid_mask


@pytest.fixture(scope="module")
def cfg():
    return Config.load()


CUT = 600


def test_future_cannot_change_past(synthetic_h1, cfg):
    res = cfg.resolved.features
    a = compute_features(synthetic_h1, res, cfg.features.set)

    tampered = synthetic_h1.copy()
    tampered.iloc[CUT:] = tampered.iloc[CUT:] * 7.0
    b = compute_features(tampered, res, cfg.features.set)

    for col in a.columns:
        np.testing.assert_allclose(
            a[col].to_numpy()[:CUT], b[col].to_numpy()[:CUT],
            equal_nan=True, rtol=0, atol=0,
            err_msg=f"Feature {col!r} aendert sich, wenn nur die Zukunft veraendert wird.",
        )


def test_removing_future_rows_does_not_change_past(synthetic_h1, cfg):
    """Features auf einem abgeschnittenen Datensatz = Features auf dem vollen."""
    res = cfg.resolved.features
    full = compute_features(synthetic_h1, res, cfg.features.set)
    truncated = compute_features(synthetic_h1.iloc[:CUT], res, cfg.features.set)
    np.testing.assert_allclose(
        full.to_numpy()[:CUT], truncated.to_numpy()[:CUT], equal_nan=True, rtol=0, atol=0,
    )


@pytest.mark.parametrize("fn", [
    lambda c: ind.rsi(c, 14),
    lambda c: ind.macd(c, 12, 26, 9)[0],
    lambda c: ind.macd(c, 12, 26, 9)[1],
    lambda c: ind.sma(c, 20),
    lambda c: ind.bollinger(c, 20, 2.0)[2],
    lambda c: ind.rolling_zscore(c, 50),
    lambda c: ind.ema(c, 12),
    lambda c: ind.wilder(c, 14),
])
def test_indicators_are_causal(fn):
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    c2 = c.copy()
    c2[200:] += 500.0
    np.testing.assert_allclose(fn(c)[:200], fn(c2)[:200], equal_nan=True, rtol=0, atol=0)


def test_warmup_is_nan_not_filled(synthetic_h1, cfg):
    res = cfg.resolved.features
    f = compute_features(synthetic_h1, res, cfg.features.set)
    assert f.iloc[:res.warmup_bars].isna().all().all(), "Warmup muss NaN sein, nicht gefuellt"
    assert valid_mask(f)[:res.warmup_bars].sum() == 0
    assert valid_mask(f)[res.warmup_bars:].any(), "Nach dem Warmup muss es gueltige Zeilen geben"


def test_no_feature_contains_absolute_price(synthetic_h1, cfg):
    """Preisniveau verzehnfachen -> Features muessen praktisch unveraendert sein."""
    res = cfg.resolved.features
    a = compute_features(synthetic_h1, res, cfg.features.set)
    scaled = synthetic_h1 * 10.0
    scaled["volume"] = synthetic_h1["volume"]          # Volumen nicht skalieren
    b = compute_features(scaled, res, cfg.features.set)
    mask = valid_mask(a) & valid_mask(b)
    for col in a.columns:
        np.testing.assert_allclose(
            a[col].to_numpy()[mask], b[col].to_numpy()[mask], rtol=1e-9, atol=1e-9,
            err_msg=f"Feature {col!r} haengt vom absoluten Preisniveau ab.",
        )


def test_feature_order_is_stable_and_documented(cfg):
    from rlmt5.features import FEATURE_ORDER
    cols = active_features(cfg.features.set)
    assert cols == [c for c in FEATURE_ORDER if c in cols]


def test_scaler_fit_ignores_data_after_fit_window(synthetic_h1, cfg):
    res = cfg.resolved.features
    f = compute_features(synthetic_h1, res, cfg.features.set)
    split = len(f) // 2

    train_only = f.iloc[:split]
    sc_a = FeatureScaler.fit(train_only, kind="robust", clip_sigma=5.0)

    tampered = f.copy()
    tampered.iloc[split:] = tampered.iloc[split:] * 50.0
    sc_b = FeatureScaler.fit(tampered.iloc[:split], kind="robust", clip_sigma=5.0)

    np.testing.assert_allclose(sc_a.center, sc_b.center, rtol=0, atol=0)
    np.testing.assert_allclose(sc_a.scale, sc_b.scale, rtol=0, atol=0)


def test_scaler_roundtrip_json(tmp_path, synthetic_h1, cfg):
    f = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    sc = FeatureScaler.fit(f.iloc[:500])
    path = sc.save_json(tmp_path / "scaler.json")
    sc2 = FeatureScaler.load_json(path)
    np.testing.assert_allclose(sc.center, sc2.center)
    np.testing.assert_allclose(sc.scale, sc2.scale)
    assert sc.columns == sc2.columns and sc.clip_sigma == sc2.clip_sigma
    pd.testing.assert_frame_equal(sc.transform(f), sc2.transform(f))


def test_scaler_rejects_column_mismatch(synthetic_h1, cfg):
    f = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    sc = FeatureScaler.fit(f.iloc[:500])
    with pytest.raises(ValueError, match="Spalten"):
        sc.transform(f.drop(columns=[f.columns[0]]))


def test_scaler_clip_bounds_respected(synthetic_h1, cfg):
    f = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    sc = FeatureScaler.fit(f.iloc[:500], clip_sigma=3.0)
    z = sc.transform(f).to_numpy()
    finite = z[np.isfinite(z)]
    assert finite.max() <= 3.0 + 1e-12 and finite.min() >= -3.0 - 1e-12


def test_scaler_handles_constant_column():
    idx = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    f = pd.DataFrame({"a": np.ones(100), "b": np.arange(100.0)}, index=idx)
    sc = FeatureScaler.fit(f)
    z = sc.transform(f)
    assert np.isfinite(z.to_numpy()).all()
    assert np.allclose(z["a"].to_numpy(), 0.0)
