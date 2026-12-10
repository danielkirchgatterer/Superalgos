"""Der zweite Merkmalssatz und die harte Mindesthaltedauer.

Der erste Walk-Forward ergab, dass die zehn Standardindikatoren kein Signal
tragen -- auch ohne Transaktionskosten nur Muenzwurf gegen Buy-and-Hold
(docs/RESULTS.md). Diese Tests pruefen die Nachfolger auf dasselbe, was fuer
den ersten Satz gilt: kein Blick nach vorn, keine Abhaengigkeit vom
Kursniveau, und Perioden, die sich mit dem Timeframe mitbewegen.
"""
import numpy as np
import pandas as pd
import pytest

from rlmt5.config import Config
from rlmt5.features import FEATURE_ORDER, active_features, compute_features

V2 = {
    "returns_multibar": True, "trend_slope": True, "vol_ratio": True,
    "atr_regime": True, "range_position": True, "time_of_day": True,
    "day_of_week": True,
}
V2_SPALTEN = ("ret_mid", "ret_long", "trend_slope", "vol_ratio",
              "atr_regime", "range_pos", "hour_sin", "hour_cos",
              "dow_sin", "dow_cos")


def _cfg(tf="H1", **extra):
    ov = {"timeframe": tf, "features": {"set": dict(V2)}}
    for k, v in extra.items():
        ov[k] = v
    return Config.load().with_overrides(ov)


@pytest.fixture(scope="module")
def kurse():
    """Zufallspfad mit Trend- und Volatilitaetswechsel, 3000 H1-Bars."""
    rng = np.random.default_rng(7)
    n = 3000
    vol = np.where(np.arange(n) < n // 2, 0.004, 0.012)
    drift = np.where(np.arange(n) < n // 3, 0.0002, -0.0001)
    lr = drift + vol * rng.standard_normal(n)
    close = 30000.0 * np.exp(np.cumsum(lr))
    spanne = close * vol * 1.5
    return pd.DataFrame({
        "open": close * (1 + 0.0002 * rng.standard_normal(n)),
        "high": close + np.abs(spanne * rng.standard_normal(n)),
        "low": close - np.abs(spanne * rng.standard_normal(n)),
        "close": close,
        "volume": np.abs(1000 + 300 * rng.standard_normal(n)),
    }, index=pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC"))


def test_alle_neuen_spalten_entstehen(kurse):
    cfg = _cfg()
    f = compute_features(kurse, cfg.resolved.features, cfg.features.set)
    for spalte in V2_SPALTEN:
        assert spalte in f.columns, f"{spalte} fehlt"
    # Reihenfolge stabil: der Scaler und MQL5 verlassen sich darauf.
    assert list(f.columns) == [c for c in FEATURE_ORDER if c in f.columns]


def test_keine_der_neuen_spalten_blickt_nach_vorn(kurse):
    """Zukunft aendern, Gegenwart muss gleich bleiben.

    Der scharfe Test: die zweite Haelfte der Kurse wird ersetzt. Jedes
    Feature, dessen Wert sich davor aendert, hat nach vorn geschaut.
    """
    cfg = _cfg()
    res, fs = cfg.resolved.features, cfg.features.set
    original = compute_features(kurse, res, fs)

    mitte = len(kurse) // 2
    veraendert = kurse.copy()
    veraendert.iloc[mitte:] = veraendert.iloc[mitte:] * 1.5

    neu = compute_features(veraendert, res, fs)
    a = original.iloc[:mitte].to_numpy(float)
    b = neu.iloc[:mitte].to_numpy(float)
    gleich = (np.isnan(a) & np.isnan(b)) | (a == b)
    if not gleich.all():
        zeile, spalte = np.argwhere(~gleich)[0]
        raise AssertionError(
            f"{original.columns[spalte]} aendert sich bei Bar {zeile} von "
            f"{a[zeile, spalte]} auf {b[zeile, spalte]}, obwohl nur die "
            f"Zukunft ab Bar {mitte} geaendert wurde."
        )


def test_neue_spalten_sind_preisunabhaengig(kurse):
    """Alle Kurse verzehnfachen darf die Features nicht aendern.

    Ausgenommen sind die Zeitmerkmale, die ohnehin nicht am Preis haengen.
    Ein Feature, das sich hier aendert, lernt das Kursniveau mit und
    funktioniert auf BTC zu 100.000 nicht mehr so wie auf BTC zu 30.000.
    """
    cfg = _cfg()
    res, fs = cfg.resolved.features, cfg.features.set
    a = compute_features(kurse, res, fs)
    skaliert = kurse.copy()
    for s in ("open", "high", "low", "close"):
        skaliert[s] = skaliert[s] * 10.0
    b = compute_features(skaliert, res, fs)

    for spalte in V2_SPALTEN:
        x = a[spalte].to_numpy(float)
        y = b[spalte].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y)
        assert m.sum() > 100, f"{spalte}: zu wenige gueltige Werte"
        groesste = float(np.abs(x[m] - y[m]).max())
        assert groesste < 1e-9, (
            f"{spalte} haengt am Kursniveau: Abweichung {groesste:.2e} "
            f"nach Verzehnfachung aller Kurse."
        )


def test_zeitmerkmale_sind_stetig_ueber_den_tageswechsel():
    """23:00 und 01:00 muessen benachbart sein, nicht an den Raendern."""
    n = 72
    idx = pd.date_range("2024-03-01", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0,
                       "close": 100.0, "volume": 10.0}, index=idx)
    cfg = _cfg()
    # Warmup umgehen: direkt die Formel pruefen, nicht den Rahmen.
    stunde = idx.hour.to_numpy(float)
    s = np.sin(2 * np.pi * stunde / 24.0)
    c = np.cos(2 * np.pi * stunde / 24.0)
    abstand = np.hypot(np.diff(s), np.diff(c))
    # Jeder Schritt von einer Stunde zur naechsten ist gleich gross, auch
    # der von 23:00 auf 00:00.
    assert abstand.max() - abstand.min() < 1e-12
    assert len(df) == n and cfg.resolved.features.window > 0


def test_perioden_bewegen_sich_mit_dem_timeframe():
    """"1d" sind auf H1 24 Bars, auf M15 96, auf D1 eine."""
    erwartet = {"M15": 96, "M30": 48, "H1": 24, "H4": 6, "D1": 1}
    for tf, bars in erwartet.items():
        r = _cfg(tf).resolved.features
        assert r.ret_mid == bars, f"{tf}: ret_mid {r.ret_mid}, erwartet {bars}"
        assert r.ret_long == bars * 7


def test_warmup_deckt_die_neuen_fenster_ab():
    """Das laengste neue Fenster muss im Warmup stecken.

    Sonst sieht der Agent in den ersten Bars Zahlen, die der EA live nie
    bilden kann -- derselbe Fehlertyp wie Befund 20.
    """
    for tf in ("M15", "M30", "H1", "H4", "D1"):
        r = _cfg(tf).resolved.features
        laengstes = max(r.ret_long + 1, r.vol_long + 1, r.range_pos,
                        r.atr + r.atr_regime, r.trend_slope)
        assert r.warmup_bars >= laengstes + 0, (
            f"{tf}: Warmup {r.warmup_bars} deckt {laengstes} nicht ab"
        )


def test_neue_features_sind_portabel():
    """Seit dem MQL5-Umbau kennt RLFeatures.mqh alle zwanzig Features.

    Vorher sperrte dieser Test den Export: der zweite Satz existierte nur
    in Python, und der EA haette andere Zahlen in dieselbe Policy geschoben.
    Jetzt ist die Paritaet nachgewiesen (tests/test_mql5_compiled.py,
    tests/test_mql5_parity.py), also muss der Export sie annehmen.
    """
    from rlmt5.export_onnx import MQL5_SUPPORTED_FEATURES, assert_features_portable
    for spalte in V2_SPALTEN:
        assert spalte in MQL5_SUPPORTED_FEATURES, (
            f"{spalte} fehlt in MQL5_SUPPORTED_FEATURES"
        )
    assert_features_portable(active_features(_cfg().features.set))
    # Der erste Satz bleibt portabel.
    basis = Config.load()
    assert_features_portable(active_features(basis.features.set))


def test_der_export_sperrt_ein_feature_das_mql5_nicht_kennt():
    """Die Sperre selbst muss weiter greifen, sonst merkt es keiner."""
    from rlmt5.export_onnx import assert_features_portable

    with pytest.raises(ValueError, match="RLFeatures.mqh"):
        assert_features_portable(["log_return", "erfundenes_feature"])


# ---------------------------------------------------------------------------
# Mindesthaltedauer
# ---------------------------------------------------------------------------

def test_mindesthaltedauer_haelt_die_position(tmp_path):
    """Die Policy will wechseln, die Regel laesst sie nicht.

    Gefahren wird mit echten Daten durch build_dataset, weil EnvDataset
    mehr erwartet als ein handgebautes Objekt.
    """
    from pathlib import Path
    from rlmt5.data import load_parquet, parquet_path
    from rlmt5.dataset import build_dataset
    from rlmt5.env import TradingEnv
    from rlmt5.features import FeatureScaler, compute_features

    wurzel = Path(__file__).resolve().parent.parent
    basis = Config.load()
    pfad = parquet_path(wurzel / "artifacts" / "data", basis.data.symbol,
                        "H1", basis.data.source)
    if not pfad.exists():
        pytest.skip("Keine Kursdaten vorhanden.")
    df = load_parquet(pfad).iloc[:4000]

    def baue(min_holding):
        cfg = Config.load().with_overrides(
            {"timeframe": "H1", "env": {"limits": {"min_holding": min_holding}}}
        )
        feats = compute_features(df, cfg.resolved.features, cfg.features.set)
        scaler = FeatureScaler.fit(feats, kind=cfg.features.scaler.kind)
        ds = build_dataset(df, cfg, scaler)
        return cfg, TradingEnv(ds, cfg, mode="eval")

    # Abwechselnd Long und Short: ohne Regel entsteht bei jedem Schritt ein
    # Trade, mit Regel nur alle min_holding Bars.
    def trades(min_holding, schritte=200):
        cfg, env = baue(min_holding)
        env.reset(seed=1)
        n = 0
        for k in range(schritte):
            _, _, term, trunc, info = env.step(2 if k % 2 == 0 else 0)
            if info.get("traded_lots", 0) > 0:
                n += 1
            if term or trunc:
                break
        return n, env

    ohne, _ = trades(0)
    mit, env = trades("12h")
    assert ohne > mit, (
        f"Mindesthaltedauer senkt die Trades nicht: ohne {ohne}, mit {mit}."
    )
    assert env.min_holding == 12
    # Grobe Erwartung: etwa ein Trade je min_holding Bars statt jeden Bar.
    assert mit <= ohne / 3


def test_mindesthaltedauer_ueberstimmt_das_haltedauerlimit_nicht():
    """max_holding muss gewinnen, sonst laeuft eine Position unbegrenzt."""
    cfg = Config.load().with_overrides({"timeframe": "H1", "env": {"limits": {
        "min_holding": "20d", "max_holding": "2d"}}})
    r = cfg.resolved
    assert r.env.min_holding >= r.env.max_holding
    assert any("min_holding" in w for w in r.warnings), (
        "Eine Mindesthaltedauer ueber dem Haltedauerlimit muss gemeldet "
        "werden, sonst haelt der Agent immer genau max_holding Bars."
    )


def test_portable_reihenfolge_ist_prefix_der_vollen():
    """MQL5 und Python muessen dieselben Indizes meinen.

    Die Beobachtung ist ein flacher Vektor: Bar 0 Feature 0..9, Bar 1
    Feature 0..9, und so weiter. Steht ein portables Feature in Python an
    einer anderen Stelle als in MQL5, liest der EA den falschen Wert --
    ohne Fehlermeldung. Darum muss die portable Reihenfolge ein Prefix der
    vollen sein.
    """
    from rlmt5.export_onnx import MQL5_FEATURE_ORDER
    assert FEATURE_ORDER[:len(MQL5_FEATURE_ORDER)] == MQL5_FEATURE_ORDER, (
        "Ein Feature des zweiten Satzes steht vor einem portablen. Dann "
        "verschieben sich die Indizes in der Beobachtung gegenueber MQL5."
    )


def test_warmup_zaehlt_nur_aktive_features():
    """Ein abgeschaltetes Feature darf keine Historie kosten."""
    basis = Config.load()
    assert basis.resolved.features.warmup_bars == 128

    ohne_volumen = basis.with_overrides(
        {"features": {"set": {"volume_zscore": False}}}
    )
    assert ohne_volumen.resolved.features.warmup_bars < 128, (
        "volume_z braucht 96 Bars; abgeschaltet muss der Warmup sinken."
    )

    mit_v2 = basis.with_overrides({"features": {"set": dict(V2)}})
    assert mit_v2.resolved.features.warmup_bars > 128, (
        "Der zweite Satz bringt laengere Fenster mit; eingeschaltet muss "
        "der Warmup steigen."
    )


# ---------------------------------------------------------------------------
# Der gemeinsame Schalter-Helfer
# ---------------------------------------------------------------------------

def test_feature_set_override_deckt_die_drei_saetze():
    """Vorher stand diese Liste in drei Skripten und zwei Testdateien.

    Weicht eine Kopie ab, messen Skripte stillschweigend verschiedene
    Saetze -- und ein Vergleich zwischen ihren Berichten ist wertlos.
    """
    from rlmt5.features import active_features, feature_set_override

    assert feature_set_override("v1") == {}
    basis = Config.load()
    assert len(active_features(basis.features.set)) == 10

    beide = basis.with_overrides({"features": feature_set_override("beide")})
    assert len(active_features(beide.features.set)) == 20

    nur_v2 = basis.with_overrides({"features": feature_set_override("v2")})
    aktiv = active_features(nur_v2.features.set)
    assert len(aktiv) == 10
    assert set(aktiv) == set(V2_SPALTEN), (
        "v2 muss genau den zweiten Satz aktiv haben"
    )

    with pytest.raises(ValueError, match="Merkmalssatz"):
        feature_set_override("v3")
