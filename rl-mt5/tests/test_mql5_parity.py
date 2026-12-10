"""Paritaet: rechnet der MQL5-Code dasselbe wie Python?

``tests/mql5_reference.py`` bildet ``mql5/Include/RLFeatures.mqh`` Zeile fuer
Zeile nach. Diese Tests stellen die Nachbildung gegen ``rlmt5`` und finden so
Formelfehler im MQL5-Code, ohne MetaTrader.

Was damit NICHT gezeigt ist: dass der MQL5-Code kompiliert, dass MetaTrader
dieselben Gleitkommawerte liefert und dass die Brokerbars denen von Binance
entsprechen. Dafuer ist ``mql5/RLParityTest.mq5`` zustaendig. Siehe
``docs/PARITY.md``.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rlmt5 import indicators as ind
from rlmt5.config import Config
from rlmt5.export_onnx import MQL5_FEATURE_ORDER as FEATURE_ORDER
from rlmt5.features import (FeatureScaler, compute_features,
                            feature_set_override)

import mql5_reference as mq

ROOT = Path(__file__).resolve().parent.parent
MQH = ROOT / "mql5" / "Include" / "RLFeatures.mqh"

TOL = 1e-10          # strenger als die Paritaetstoleranz von 1e-5


@pytest.fixture
def prices(synthetic_h1):
    df = synthetic_h1
    return (df["open"].to_numpy(float), df["high"].to_numpy(float),
            df["low"].to_numpy(float), df["close"].to_numpy(float),
            df["volume"].to_numpy(float))


# ---------------------------------------------------------------------------
# Einzelindikatoren
# ---------------------------------------------------------------------------

def test_true_range(prices):
    _, h, l, c, _ = prices
    np.testing.assert_allclose(mq.true_range(h, l, c), ind.true_range(h, l, c),
                               rtol=0, atol=TOL)


@pytest.mark.parametrize("period", [2, 14, 50])
def test_wilder_including_the_seed(prices, period):
    """Der Startwert ist der Knackpunkt: SMA der ersten p Werte."""
    _, h, l, c, _ = prices
    tr = ind.true_range(h, l, c)
    a, b = mq.wilder(tr, period), ind.wilder(tr, period)
    assert np.isnan(a[:period - 1]).all() and np.isnan(b[:period - 1]).all()
    np.testing.assert_allclose(a[period - 1:], b[period - 1:], rtol=0, atol=TOL)


@pytest.mark.parametrize("period", [9, 12, 26])
def test_ema_initialisation(prices, period):
    """alpha = 2/(p+1), y[0] = x[0] -- kein SMA-Seed."""
    _, _, _, c, _ = prices
    np.testing.assert_allclose(mq.ema(c, period), ind.ema(c, period), rtol=0, atol=TOL)


@pytest.mark.parametrize("period", [14, 21])
def test_rsi(prices, period):
    _, _, _, c, _ = prices
    a, b = mq.rsi(c, period), ind.rsi(c, period)
    m = ~np.isnan(b)
    np.testing.assert_allclose(a[m], b[m], rtol=0, atol=TOL)
    assert np.isnan(a[~m]).all(), "NaN-Bereiche muessen uebereinstimmen"


def test_rsi_edge_cases():
    """Nur Gewinne -> 100, nur Verluste -> 0. Sonst 0/0."""
    up = np.arange(1.0, 40.0)
    down = np.arange(40.0, 1.0, -1.0)
    assert mq.rsi(up, 14)[-1] == pytest.approx(100.0)
    assert mq.rsi(down, 14)[-1] == pytest.approx(0.0)
    np.testing.assert_allclose(mq.rsi(up, 14)[14:], ind.rsi(up, 14)[14:], atol=TOL)
    np.testing.assert_allclose(mq.rsi(down, 14)[14:], ind.rsi(down, 14)[14:], atol=TOL)


def test_macd(prices):
    _, _, _, c, _ = prices
    line, sig, hist = mq.macd(c, 12, 26, 9)
    pl, ps = ind.macd(c, 12, 26, 9)
    np.testing.assert_allclose(line, pl, rtol=0, atol=TOL)
    np.testing.assert_allclose(sig, ps, rtol=0, atol=TOL)
    np.testing.assert_allclose(hist, pl - ps, rtol=0, atol=TOL)


@pytest.mark.parametrize("period", [20, 50])
def test_sma(prices, period):
    _, _, _, c, _ = prices
    a, b = mq.sma(c, period), ind.sma(c, period)
    m = ~np.isnan(b)
    np.testing.assert_allclose(a[m], b[m], rtol=0, atol=1e-8)


def test_rolling_std_uses_population_divisor(prices):
    """Divisor N, nicht N-1. pandas.std() nimmt ohne ddof=0 das falsche."""
    _, _, _, c, _ = prices
    a = mq.rolling_std(c, 20)
    b = ind.rolling_std_population(c, 20)
    m = ~np.isnan(b)
    np.testing.assert_allclose(a[m], b[m], rtol=0, atol=1e-8)
    # Gegenprobe: mit N-1 waere es messbar anders.
    import pandas as pd
    falsch = pd.Series(c).rolling(20).std(ddof=1).to_numpy()
    assert not np.allclose(a[m], falsch[m], atol=1e-8), (
        "Divisor N und N-1 sind hier nicht unterscheidbar - Test ist blind"
    )


def test_rolling_zscore_constant_series_is_zero():
    x = np.full(50, 7.0)
    z = mq.rolling_zscore(x, 20)
    assert np.all(z[19:] == 0.0)
    np.testing.assert_allclose(z[19:], ind.rolling_zscore(x, 20)[19:], atol=TOL)


# ---------------------------------------------------------------------------
# Die ganze Feature-Matrix
# ---------------------------------------------------------------------------

def _periods(cfg):
    f = cfg.resolved.features
    return {"atr": f.atr, "rsi": f.rsi, "macd_fast": f.macd_fast,
            "macd_slow": f.macd_slow, "macd_signal": f.macd_signal,
            "bollinger": f.bollinger, "bollinger_std": f.bollinger_std,
            "sma_dist": f.sma_dist, "volume_z": f.volume_z,
            "ret_mid": f.ret_mid, "ret_long": f.ret_long,
            "trend_slope": f.trend_slope, "vol_short": f.vol_short,
            "vol_long": f.vol_long, "atr_regime": f.atr_regime,
            "range_pos": f.range_pos}


# Aus rlmt5, nicht als Kopie: eine abweichende Kopie wuerde einen anderen
# Satz pruefen als die Skripte messen.
V2_SCHALTER = feature_set_override("beide")["set"]


def _epoch_sekunden(df):
    """Zeitstempel als Epoch-Sekunden, wie MQL5 sie in rates[].time hat."""
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return np.asarray(idx.tz_convert("UTC").tz_localize(None),
                      dtype="datetime64[s]").astype("int64")


@pytest.mark.parametrize("satz", ["v1", "v1+v2"])
@pytest.mark.parametrize("tf", ["M15", "H1", "H4"])
def test_feature_matrix_matches_python(synthetic_h1, tf, satz):
    """Jedes Feature, auf jeder Bar nach dem Warmup -- beide Saetze.

    Der zweite Satz traegt den positiven Befund aus docs/RESULTS.md; ohne
    ihn hier waere nur der Teil geprueft, der allein nicht traegt.
    """
    aenderung = {"timeframe": tf}
    if satz == "v1+v2":
        aenderung["features"] = {"set": dict(V2_SCHALTER)}
    cfg = Config.load().with_overrides(aenderung)
    o, h, l, c, v = (synthetic_h1[k].to_numpy(float)
                     for k in ("open", "high", "low", "close", "volume"))

    n_feat = len(cfg.resolved.features.active)
    got = mq.compute_features(o, h, l, c, v, _periods(cfg),
                              times=_epoch_sekunden(synthetic_h1),
                              n_features=n_feat)
    want = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)

    erwartet = list(FEATURE_ORDER[:n_feat])
    assert list(want.columns) == erwartet, (
        "Reihenfolge weicht ab. Geprueft wird gegen MQL5_FEATURE_ORDER: die "
        f"Features, die RLFeatures.mqh kennt ({n_feat} aktiv)."
    )
    warm = cfg.resolved.features.warmup_bars
    w = want.to_numpy(float)

    fehler = []
    for k, name in enumerate(erwartet):
        a, b = got[warm:, k], w[warm:, k]
        m = ~np.isnan(b)
        if not m.any():
            fehler.append(f"{name}: Python liefert nirgends einen Wert")
            continue
        if np.any(np.isnan(a[m])):
            fehler.append(f"{name}: NaN im MQL5-Pfad, wo Python einen Wert hat")
            continue
        d = float(np.max(np.abs(a[m] - b[m])))
        if d > 1e-9:
            fehler.append(f"{name}: max. Abweichung {d:.3g}")
    assert not fehler, "\n".join(fehler)


def test_feature_order_is_identical():
    assert mq.FEATURE_ORDER == FEATURE_ORDER


def test_scaling_order_center_divide_then_clip():
    """Erst zentrieren und teilen, dann begrenzen.

    Wer zuerst begrenzt, bekommt andere Werte -- und der Fehler faellt nur
    bei Ausreissern auf, also genau dann, wenn es darauf ankommt.
    """
    center = np.array([1.0, 0.0])
    scale = np.array([2.0, 1.0])
    row = np.array([101.0, 0.5])
    got = mq.scale_row(row, center, scale, clip_sigma=5.0)
    assert got[0] == pytest.approx(5.0), "muss auf +5 begrenzt sein"
    assert got[1] == pytest.approx(0.5)
    # Erst begrenzen, dann teilen, ergaebe (5-1)/2 = 2.0 statt 5.0.
    assert got[0] != pytest.approx(2.0)


def test_observation_matches_env(synthetic_h1):
    """Die gebaute Beobachtung muss der des Environments gleichen."""
    from rlmt5.dataset import build_dataset
    from rlmt5.env import TradingEnv

    cfg = Config.load().with_overrides({
        "timeframe": "H1", "features": {"window": 8},
        "env": {"episode": {"length": "5d", "min_length": "2d", "min_start_offset": 0}},
    })
    feats = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    scaler = FeatureScaler.fit(feats, kind=cfg.features.scaler.kind,
                               clip_sigma=cfg.features.clip.sigma)
    ds = build_dataset(synthetic_h1, cfg, scaler)
    env = TradingEnv(ds, cfg, mode="eval")
    obs_env, _ = env.reset()
    bar = env.i

    o, h, l, c, v = (synthetic_h1[k].to_numpy(float)
                     for k in ("open", "high", "low", "close", "volume"))
    raw = mq.compute_features(o, h, l, c, v, _periods(cfg))
    obs_mq = mq.build_observation(
        raw, bar, 8, np.asarray(scaler.center), np.asarray(scaler.scale),
        cfg.features.clip.sigma, position=0.0, bars_norm=0.0, dd_norm=0.0,
    )
    assert obs_mq is not None, "MQL5-Pfad liefert keine Beobachtung"
    assert obs_mq.shape == obs_env.shape
    d = float(np.max(np.abs(obs_mq - obs_env)))
    assert d < 1e-5, f"Beobachtung weicht um {d:.3g} ab"


def test_observation_refuses_incomplete_window(synthetic_h1):
    """Im Warmup darf keine Beobachtung entstehen -- der EA darf dort nicht handeln."""
    cfg = Config.load().with_overrides({"timeframe": "H1", "features": {"window": 8}})
    o, h, l, c, v = (synthetic_h1[k].to_numpy(float)
                     for k in ("open", "high", "low", "close", "volume"))
    raw = mq.compute_features(o, h, l, c, v, _periods(cfg))
    assert mq.build_observation(raw, 10, 8, np.zeros(10), np.ones(10), 5.0,
                                0.0, 0.0, 0.0) is None


# ---------------------------------------------------------------------------
# Die Nachbildung muss zur .mqh passen
# ---------------------------------------------------------------------------

def test_reference_matches_mqh_source():
    """Wird RLFeatures.mqh geaendert, muss mql5_reference.py mitgeaendert werden.

    Dieser Test kann das nicht erzwingen, aber er haelt die Stellen fest, an
    denen beide Dateien dieselbe Formel nennen muessen. Faellt er, ist eine
    der beiden Seiten angefasst worden, ohne die andere.
    """
    src = MQH.read_text(encoding="utf-8")
    pflicht = [
        # Wilder-Seed und -Rekursion
        r"out\[period - 1\] = sum / period",
        r"out\[i\] = \(out\[i - 1\] \* \(period - 1\) \+ x\[i\]\) / period",
        # EMA
        r"double alpha = 2\.0 / \(period \+ 1\.0\)",
        r"out\[0\] = x\[0\]",
        # Population-Std
        r"out\[i\] = MathSqrt\(v / period\)",
        # Die drei zuvor falschen Features
        r"feat\[b \+ 3\] = .*close\[i\] - smad\[i\]",
        r"feat\[b \+ 4\] = .*rsi\[i\] / 100\.0 - 0\.5",
        r"2\.0 \* RL_BOLLINGER_STD \* bbs\[i\]",
        # Skalierreihenfolge
        r"double v = \(row\[k\] - ScalerCenter\[k\]\) / s",
    ]
    fehlt = [p for p in pflicht if not re.search(p, src)]
    assert not fehlt, "Formeln in RLFeatures.mqh nicht gefunden:\n" + "\n".join(fehlt)


def test_mqh_does_not_use_builtin_indicator_handles():
    """iATR, iRSI und iBands duerfen nicht verwendet werden.

    Ihre Initialisierung haengt davon ab, wie viele Bars der Chart hat. Das
    ist genau die Art Abweichung, die live auftritt und im Tester nicht.
    """
    src = MQH.read_text(encoding="utf-8")
    code = "\n".join(line for line in src.splitlines()
                     if not line.strip().startswith("//"))
    for verboten in ("iATR(", "iRSI(", "iBands(", "iMACD(", "iMA(", "iStdDev("):
        assert verboten not in code, f"{verboten} wird verwendet"
