"""Der echte MQL5-Quelltext, uebersetzt und gegen Python gestellt.

``tests/mql5_harness`` schreibt ``mql5/Include/RLFeatures.mqh`` mit
``transpile.py`` auf C++-Deklarationen um -- Formeln bleiben unangetastet,
was ueber die Zahl der Rechenoperationen geprueft wird -- und uebersetzt das
mit g++. Diese Tests fahren das Programm auf echten BTCUSD-Bars und
vergleichen jeden Featurewert und die fertige Beobachtung mit ``rlmt5``.

Damit ist nachgewiesen:
  * ``RLFeatures.mqh`` uebersetzt ohne Fehler,
  * jede Formel darin liefert dieselben Zahlen wie Python.

Nicht nachgewiesen:
  * MetaTrader uebersetzt mit seinem eigenen Compiler und kann
    Gleitkommaoperationen anders anordnen,
  * die Bars des Brokers sind andere als die hier eingespeisten.
Dafuer ist ``mql5/RLParityTest.mq5`` zustaendig; ``docs/PARITY.md`` fuehrt
beide Ebenen auf.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rlmt5.config import Config
from rlmt5.export_onnx import MQL5_FEATURE_ORDER as FEATURE_ORDER
from rlmt5.features import (FeatureScaler, compute_features,
                            feature_set_override)

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "tests" / "mql5_harness"

pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None, reason="g++ nicht vorhanden"
)


@pytest.fixture(scope="module")
def gebaut(tmp_path_factory):
    """RLFeatures.mqh mit einem Scaler uebersetzen, dessen Werte wir kennen."""
    out = tmp_path_factory.mktemp("mql5")
    cfg = Config.load().with_overrides({"timeframe": "H1", "features": {"window": 8}})
    aktiv = list(cfg.resolved.features.active)

    # Einen Scaler-Header mit bekannten Werten erzeugen: Zentrum 0, Streuung 1.
    # So trennt der Test Featurefehler von Skalierfehlern.
    class _Eins:
        center = [0.0] * len(aktiv)
        scale = [1.0] * len(aktiv)
        columns = list(aktiv)
        clip_sigma = cfg.features.clip.sigma
        kind = "robust"
        fit_rows = 0
        fit_start = "-"
        fit_end = "-"
        to_mqh = FeatureScaler.to_mqh

    header = out / "RLScaler.mqh"
    _Eins.to_mqh(_Eins(), header, resolved=cfg.resolved.features, window=8,
                 env=cfg.resolved.env)

    r = subprocess.run(
        ["bash", str(HARNESS / "build.sh"), str(header), str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"Build fehlgeschlagen:\n{r.stdout}\n{r.stderr}"
    binary = out / "rlfeatures"
    assert binary.exists()
    return binary, cfg, r.stdout


def _run(binary, df, window):
    o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float);  c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    # Die Zeitstempel braucht RLComputeFeatures fuer hour_sin/cos und
    # dow_sin/cos. Als Epoch-Sekunden, weil MQL5 datetime genau das ist.
    import pandas as pd
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    # Nicht ueber astype("int64") // 1e9: der Index ist datetime64[us], die
    # Zahl also Mikrosekunden, und die Division waere um Faktor 1000 daneben.
    # Genau das hat die vier Zeitfeatures erst konstant aussehen lassen.
    sek = np.asarray(idx.tz_convert("UTC").tz_localize(None),
                     dtype="datetime64[s]").astype("int64")
    n = len(df)
    lines = [f"{n} {window}"]
    # Volle Genauigkeit, aber als reine Zahl: repr() eines numpy-Skalars
    # ergibt "np.float64(...)", was C++ nicht lesen kann.
    for i in range(n):
        zahlen = " ".join(f"{float(x):.17g}" for x in (o[i], h[i], l[i], c[i], v[i]))
        lines.append(f"{zahlen} {int(sek[i])}")
    r = subprocess.run([str(binary)], input="\n".join(lines), capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, f"Lauf fehlgeschlagen: {r.stderr}"
    parts = r.stdout.strip().split("\n")
    warm = int(parts[0])
    werte = np.array([float(x) for x in parts[1].split()])
    assert werte.size % n == 0, f"{werte.size} Werte passen nicht zu {n} Bars"
    feat = werte.reshape(n, werte.size // n)
    n_obs = int(parts[2])
    obs = np.array([float(x) for x in parts[3].split()]) if n_obs else None
    return warm, feat, obs


def test_mqh_compiles_without_touching_formulas(gebaut):
    """Der Build zaehlt die Rechenoperationen vor und nach dem Umschreiben."""
    _, _, stdout = gebaut
    assert "Rechenoperationen vor/nach" in stdout
    zeile = [l for l in stdout.splitlines() if "Rechenoperationen" in l][0]
    vor, nach = zeile.split()[-3], zeile.split()[-1]
    assert vor == nach, f"Formeln wurden angefasst: {vor} -> {nach}"


def test_every_feature_matches_python_on_real_bars(gebaut):
    """Jedes der zehn Features auf 3.000 echten H1-Bars."""
    binary, cfg, _ = gebaut
    from rlmt5.data import load_parquet, parquet_path

    p = parquet_path(ROOT / cfg.data.cache_dir, cfg.data.symbol, "H1", cfg.data.source)
    if not p.exists():
        pytest.skip("H1-Parquet fehlt - zuerst scripts/01_fetch_data.py")
    df = load_parquet(p).iloc[:3000]

    warm, got, _ = _run(binary, df, 8)
    want = compute_features(df, cfg.resolved.features, cfg.features.set).to_numpy(float)

    start = cfg.resolved.features.warmup_bars
    fehler = []
    for k, name in enumerate(cfg.resolved.features.active):
        a, b = got[start:, k], want[start:, k]
        m = np.isfinite(b)
        if not m.any():
            continue
        if not np.all(np.isfinite(a[m])):
            fehler.append(f"{name}: MQL5 liefert kein Ergebnis, wo Python eines hat")
            continue
        d = float(np.max(np.abs(a[m] - b[m])))
        rel = d / max(1e-12, float(np.max(np.abs(b[m]))))
        if d > 1e-9 and rel > 1e-9:
            fehler.append(f"{name}: max. Abweichung {d:.3g} (relativ {rel:.3g})")
    assert not fehler, "\n".join(fehler)
    assert warm <= cfg.resolved.features.warmup_bars + 1


def test_observation_matches_env_on_real_bars(gebaut):
    """Die vom MQL5-Code gebaute Beobachtung gegen die des Environments."""
    binary, cfg, _ = gebaut
    from rlmt5.data import load_parquet, parquet_path
    from rlmt5.dataset import build_dataset
    from rlmt5.env import TradingEnv

    p = parquet_path(ROOT / cfg.data.cache_dir, cfg.data.symbol, "H1", cfg.data.source)
    if not p.exists():
        pytest.skip("H1-Parquet fehlt")
    df = load_parquet(p).iloc[:3000]

    # Scaler mit Zentrum 0 und Streuung 1, wie im uebersetzten Header.
    aktiv = list(cfg.resolved.features.active)
    scaler = FeatureScaler(
        kind="robust", center=np.zeros(len(aktiv)),
        scale=np.ones(len(aktiv)), columns=aktiv,
        clip_sigma=cfg.features.clip.sigma, fit_rows=0,
    )
    sub = cfg.with_overrides({
        "env": {"episode": {"length": 500, "min_length": 200, "min_start_offset": 0}},
    })
    ds = build_dataset(df, sub, scaler)
    env = TradingEnv(ds, sub, mode="eval")

    # Das Harness baut die Beobachtung fuer die letzte Bar.
    _, _, obs_mq = _run(binary, df, 8)
    assert obs_mq is not None, "MQL5 liefert keine Beobachtung"

    bar = len(df) - 1
    feats = compute_features(df, sub.resolved.features, sub.features.set)
    rows = scaler.transform(feats.iloc[bar - 7:bar + 1])
    want = np.concatenate([np.asarray(rows, dtype=np.float64).ravel(),
                           [0.0, 0.0, 0.0]])
    assert obs_mq.shape == want.shape, f"{obs_mq.shape} gegen {want.shape}"
    d = float(np.max(np.abs(obs_mq - want)))
    # float32 im MQL5-Pfad: 1e-6 ist die Breite, nicht die Formel.
    assert d < 1e-5, f"Beobachtung weicht um {d:.3g} ab"


def test_clipping_is_applied_after_scaling(gebaut):
    """Begrenzung auf +-clip_sigma greift, und zwar nach dem Teilen."""
    binary, cfg, _ = gebaut
    from rlmt5.data import load_parquet, parquet_path

    p = parquet_path(ROOT / cfg.data.cache_dir, cfg.data.symbol, "H1", cfg.data.source)
    if not p.exists():
        pytest.skip("H1-Parquet fehlt")
    df = load_parquet(p).iloc[:3000]
    _, _, obs = _run(binary, df, 8)
    assert obs is not None
    lim = cfg.features.clip.sigma
    assert np.all(np.abs(obs[:-3]) <= lim + 1e-6), (
        f"Werte ausserhalb +-{lim}: {obs[:-3][np.abs(obs[:-3]) > lim + 1e-6][:5]}"
    )


# ---------------------------------------------------------------------------
# Mutationsprobe: findet der Vergleich einen Fehler ueberhaupt?
# ---------------------------------------------------------------------------

MUTATIONEN = [
    # (Beschreibung, Suchtext, Ersatz)
    ("Wilder-Startwert als erster Wert statt SMA",
     "out[period - 1] = sum / period;", "out[period - 1] = x[period - 1];"),
    ("EMA mit SMA-Seed statt x[0]",
     "out[0] = x[0];", "out[0] = (x[0] + x[1]) / 2.0;"),
    ("Standardabweichung mit Divisor N-1",
     "out[i] = MathSqrt(v / period);", "out[i] = MathSqrt(v / (period - 1));"),
    ("RSI falsch zentriert",
     "rsi[i] / 100.0 - 0.5", "(rsi[i] - 50.0) / 50.0"),
    # Nur mit bollinger_std != 2 unterscheidbar: bei 2,0 ist
    # 2.0 * RL_BOLLINGER_STD zahlenmaessig gleich 4,0. Der Test setzt dafuer
    # eigens 2,5, sonst waere er blind und wuerde das nicht merken.
    ("Bollinger-Breite mit festem Faktor 4",
     "(2.0 * RL_BOLLINGER_STD * bbs[i]) / bbm[i]", "(4.0 * bbs[i]) / bbm[i]"),
    ("atr_close_dist gegen den Vorgaenger-Close",
     "(close[i] - smad[i]) / a", "(close[i] - close[i - 1]) / a"),
    ("MACD-Histogramm als Signallinie",
     "feat[b + 6] = hist[i] / a;", "feat[b + 6] = sig[i] / a;"),
    ("Begrenzung vor dem Teilen",
     "double v = (row[k] - ScalerCenter[k]) / s;",
     "double v = row[k] - ScalerCenter[k]; "
     "if(v > RL_CLIP_SIGMA) v = RL_CLIP_SIGMA; v = v / s;"),
]


@pytest.mark.parametrize("beschreibung,alt,neu", MUTATIONEN,
                         ids=[m[0][:40] for m in MUTATIONEN])
def test_comparison_catches_a_broken_formula(tmp_path, beschreibung, alt, neu):
    """Jede Mutation einer Formel muss den Vergleich zum Fehlschlagen bringen.

    Ohne diese Probe waere nicht gezeigt, dass der Vergleich etwas findet.
    Ein Test, der auch bei falschen Formeln gruen bleibt, ist schlimmer als
    kein Test.
    """
    from rlmt5.data import load_parquet, parquet_path

    over = {"timeframe": "H1", "features": {"window": 8}}
    if "Bollinger" in beschreibung:
        # Bei bollinger_std = 2,0 ist der feste Faktor 4 nicht von
        # 2 * RL_BOLLINGER_STD zu unterscheiden.
        over["features"] = {"window": 8, "periods": {"bollinger_std": 2.5}}
    cfg = Config.load().with_overrides(over)
    p = parquet_path(ROOT / cfg.data.cache_dir, cfg.data.symbol, "H1", cfg.data.source)
    if not p.exists():
        pytest.skip("H1-Parquet fehlt")

    quelle = (ROOT / "mql5" / "Include" / "RLFeatures.mqh").read_text(encoding="utf-8")
    assert alt in quelle, f"Suchtext nicht gefunden: {alt!r}"
    kaputt = tmp_path / "RLFeatures.mqh"
    kaputt.write_text(quelle.replace(alt, neu, 1), encoding="utf-8")

    # Scaler mit Zentrum 0 und Streuung 1 -- ausser fuer die Clip-Mutation,
    # die eine Streuung != 1 braucht, um sichtbar zu werden.
    streuung = 2.0 if "Begrenzung" in beschreibung else 1.0
    header = tmp_path / "RLScaler.mqh"
    aktiv = list(cfg.resolved.features.active)
    scaler = FeatureScaler(
        kind="robust", center=np.zeros(len(aktiv)),
        scale=np.full(len(aktiv), streuung), columns=aktiv,
        clip_sigma=cfg.features.clip.sigma, fit_rows=0,
    )
    scaler.to_mqh(header, resolved=cfg.resolved.features, window=8,
                  env=cfg.resolved.env)

    # Mit der verfaelschten .mqh bauen.
    r = subprocess.run(
        ["bash", str(HARNESS / "build.sh"), str(header), str(tmp_path / "b"),
         str(kaputt)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"Build der Mutation fehlgeschlagen:\n{r.stderr}"

    df = load_parquet(p).iloc[:1500]
    _, got, obs = _run(tmp_path / "b" / "rlfeatures", df, 8)
    want = compute_features(df, cfg.resolved.features, cfg.features.set).to_numpy(float)
    start = cfg.resolved.features.warmup_bars

    abweichung = 0.0
    for k in range(len(aktiv)):
        a, b = got[start:, k], want[start:, k]
        m = np.isfinite(b) & np.isfinite(a)
        if m.any():
            abweichung = max(abweichung, float(np.max(np.abs(a[m] - b[m]))))
    # Die Clip-Mutation wirkt erst beim Skalieren, nicht in den Rohfeatures.
    if "Begrenzung" in beschreibung:
        assert obs is not None
        rows = scaler.transform(
            compute_features(df, cfg.resolved.features, cfg.features.set).iloc[-8:]
        )
        want_obs = np.concatenate([np.asarray(rows, float).ravel(), [0.0, 0.0, 0.0]])
        abweichung = float(np.max(np.abs(obs - want_obs)))

    assert abweichung > 1e-6, (
        f"Mutation {beschreibung!r} blieb unentdeckt "
        f"(max. Abweichung {abweichung:.3g}) - der Vergleich ist blind"
    )


# ---------------------------------------------------------------------------
# Der EMA-Vorlauf. Diese Tests halten einen konkreten Fehlschlag fest: der
# erste Durchlauf des Paritaetstests riss mit 168 Bars Vorlauf 51 von 500
# Beobachtungen, groesste Abweichung 3.7e-04 auf ``macd_hist_atr``. Die
# Formeln waren richtig -- zu kurz war die Reihe, auf der MQL5 rechnete.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def paritaet_gebaut(tmp_path_factory):
    """rlparity mit dem echten exportierten Scaler-Header uebersetzen."""
    header = ROOT / "artifacts" / "onnx" / "RLScaler.mqh"
    if not header.exists():
        pytest.skip("Kein Export vorhanden (scripts/07_export_onnx.py).")
    out = tmp_path_factory.mktemp("rlparity")
    r = subprocess.run(
        ["bash", str(HARNESS / "build.sh"), str(header), str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"Build fehlgeschlagen:\n{r.stdout}\n{r.stderr}"
    return out / "rlparity"


def _kuerzen(bars: Path, expect: Path, ziel: Path, weg: int) -> tuple[Path, Path]:
    """Vorlauf in bars.csv um ``weg`` Bars kuerzen, Zeilennummern mitziehen."""
    zeilen = bars.read_text(encoding="utf-8").splitlines()
    kopf, daten = zeilen[0], zeilen[1:]
    b = ziel / f"bars{weg}.csv"
    b.write_text("\n".join([kopf] + daten[weg:]) + "\n", encoding="utf-8")

    zeilen = expect.read_text(encoding="utf-8").splitlines()
    raus = [zeilen[0]]
    for z in zeilen[1:]:
        t = z.split(";")
        t[0] = str(int(t[0]) - weg)
        raus.append(";".join(t))
    e = ziel / f"expect{weg}.csv"
    e.write_text("\n".join(raus) + "\n", encoding="utf-8")
    return b, e


def _lauf(binary: Path, bars: Path, expect: Path, tol: str = "1e-5"):
    r = subprocess.run([str(binary), str(bars), str(expect), tol],
                       capture_output=True, text=True)
    werte = {}
    for zeile in r.stdout.splitlines():
        teile = zeile.split()
        if len(teile) == 2:
            werte[teile[0]] = teile[1]
    return r.returncode, werte


def test_ema_konvergenz_ist_berechnet_nicht_geraten():
    """Der Vorlauf folgt aus der Abklingrate, nicht aus einem Bauchwert."""
    import math
    f = Config.load().with_overrides({"timeframe": "H1"}).resolved.features
    erwartet = 0
    for periode in (f.macd_slow, f.macd_signal):
        alpha = 2.0 / (periode + 1.0)
        erwartet += int(math.ceil(math.log(1e-12) / math.log(1.0 - alpha)))
    assert f.ema_convergence_bars == erwartet
    assert f.mql5_bars_needed == f.warmup_bars + f.ema_convergence_bars
    # Der alte, zu kurze Vorlauf muss klar darunter liegen.
    assert f.warmup_bars + f.window + 8 < f.mql5_bars_needed


def test_ema_startwert_wirkt_laenger_als_der_indikator_warmup():
    """Messung statt Behauptung: kurzer Vorlauf veraendert den MACD.

    Wilder- und SMA-Indikatoren vergessen ihren Startwert nach ``periode``
    Bars vollstaendig. Der EMA nicht -- darum reicht ``warmup_bars`` fuer ihn
    nicht aus.
    """
    from rlmt5.data import load_parquet, parquet_path
    cfg = Config.load().with_overrides({"timeframe": "H1"})
    pfad = parquet_path(ROOT / "artifacts" / "data", cfg.data.symbol, "H1",
                        cfg.data.source)
    if not pfad.exists():
        pytest.skip("Keine Kursdaten vorhanden.")
    df = load_parquet(pfad).iloc[:20000]
    res = cfg.resolved.features
    ganz = compute_features(df, res, cfg.features.set).to_numpy(float)
    ziel = 19000

    def abweichung(vorlauf: int) -> float:
        teil = compute_features(df.iloc[ziel - vorlauf:ziel + 1], res,
                               cfg.features.set).to_numpy(float)
        a, b = teil[-1], ganz[ziel]
        m = np.isfinite(a) & np.isfinite(b)
        return float(np.abs(a[m] - b[m]).max())

    kurz = abweichung(res.warmup_bars + res.window + 8)
    lang = abweichung(res.mql5_bars_needed)
    assert kurz > 1e-7, (
        f"Erwartet war eine messbare Abweichung bei kurzem Vorlauf, "
        f"gemessen {kurz:.2e}. Dann greift der Test nicht mehr."
    )
    assert lang < 1e-9, f"Voller Vorlauf weicht noch um {lang:.2e} ab."
    assert lang < kurz / 100


def test_paritaet_haelt_mit_vollem_vorlauf(paritaet_gebaut):
    """Der echte Export, Ende zu Ende durch den uebersetzten MQL5-Code."""
    onnx = ROOT / "artifacts" / "onnx"
    bars = next(onnx.glob("*.bars.csv"), None)
    if bars is None:
        pytest.skip("Keine bars.csv im Export.")
    expect = bars.with_name(bars.name.replace(".bars.csv", ".expect.csv"))
    code, w = _lauf(paritaet_gebaut, bars, expect)
    assert int(w["uebersprungen"]) == 0, (
        f"{w['uebersprungen']} Referenzbars uebersprungen -- der Vorlauf in "
        f"{bars.name} reicht nicht."
    )
    assert int(w["obs_fehler"]) == 0, (
        f"{w['obs_fehler']} von {w['geprueft']} Beobachtungen ausser Toleranz, "
        f"groesste Abweichung {w['max_abweichung']}."
    )
    assert code == 0


@pytest.mark.parametrize("weg", [476, 576])
def test_zu_kurzer_vorlauf_wird_verweigert_nicht_falsch_gerechnet(
    paritaet_gebaut, tmp_path, weg
):
    """Der eigentliche Fix: lieber nichts liefern als etwas Falsches.

    Vor dem Vorlauf-Check in ``RLBuildObservation`` rechnete MQL5 auf einer
    zu kurzen Reihe weiter und meldete Abweichungen, die wie ein Formelfehler
    aussahen. Jetzt verweigert es die Beobachtung -- genau wie der EA es im
    Livebetrieb tun muss.
    """
    onnx = ROOT / "artifacts" / "onnx"
    bars = next(onnx.glob("*.bars.csv"), None)
    if bars is None:
        pytest.skip("Keine bars.csv im Export.")
    expect = bars.with_name(bars.name.replace(".bars.csv", ".expect.csv"))
    b, e = _kuerzen(bars, expect, tmp_path, weg)
    code, w = _lauf(paritaet_gebaut, b, e)
    assert int(w["uebersprungen"]) > 0, "Kurzer Vorlauf blieb unbemerkt."
    assert int(w["obs_fehler"]) == 0, (
        "Uebersprungen wurde erkannt, aber es kamen trotzdem falsche Werte "
        "durch. Dann greift der Vorlauf-Check nicht vollstaendig."
    )
    assert code != 0, "Ein zu kurzer Vorlauf muss als Fehlschlag gelten."


def test_paritaetsexport_erzwingt_den_vorlauf():
    """write_parity_csv darf keinen zu kurzen Vorlauf mehr schreiben."""
    import pandas as pd
    from rlmt5.export_onnx import write_parity_csv
    res = Config.load().with_overrides({"timeframe": "H1"}).resolved.features
    n = res.mql5_bars_needed + res.window + 40
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
         "volume": 10.0}, index=idx
    )
    refs = [{"bar_index": n - 5, "observation": [0.0, 1.0], "action": 1}]
    ziel = Path(ROOT / "artifacts") if False else None
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # Zu kleiner Wunsch-Lookback wird angehoben, nicht uebernommen.
        b, _ = write_parity_csv(df, refs, d / "b.csv", d / "e.csv",
                                index_offset=0, lookback=50, resolved=res)
        zeilen = b.read_text(encoding="utf-8").splitlines()
        assert len(zeilen) - 1 >= res.mql5_bars_needed

        # Reicht die Historie nicht, muss es krachen statt stillschweigend
        # zu kuerzen.
        schmal = df.iloc[-(res.mql5_bars_needed // 2):]
        refs2 = [{"bar_index": len(schmal) - 5, "observation": [0.0],
                  "action": 0}]
        with pytest.raises(ValueError, match="Vorlauf"):
            write_parity_csv(schmal, refs2, d / "b2.csv", d / "e2.csv",
                             index_offset=0, resolved=res)


# ---------------------------------------------------------------------------
# Zweiter Merkmalssatz (Features 10-19)
# ---------------------------------------------------------------------------
# Der positive Befund aus docs/RESULTS.md haengt an diesen zehn Features: der
# erste Satz allein liegt unter seinem eigenen Buy-and-Hold. Ohne Paritaet auf
# dem zweiten Satz ist der Befund also nicht handelbar, und der ONNX-Export
# waere eine Attrappe. Deshalb dieselbe Pruefung wie oben, nur mit allen
# zwanzig Features eingeschaltet.

# Aus rlmt5, nicht als Kopie: eine abweichende Kopie wuerde einen anderen
# Satz pruefen als die Skripte messen.
V2_SCHALTER = feature_set_override("beide")["set"]


def test_mql5_feature_order_matches_python():
    """Beide Reihenfolgen muessen Zeichen fuer Zeichen gleich sein.

    Wuerde eine Seite erweitert und die andere nicht, schiebe der EA
    stillschweigend andere Zahlen in dieselbe Policy -- ohne Fehlermeldung
    und mit plausibel aussehenden Aktionen.
    """
    from rlmt5.features import FEATURE_ORDER as PY_ORDER

    assert tuple(FEATURE_ORDER) == tuple(PY_ORDER), (
        "rlmt5.export_onnx.MQL5_FEATURE_ORDER und rlmt5.features.FEATURE_ORDER "
        "sind auseinandergelaufen"
    )


@pytest.fixture(scope="module")
def gebaut_v2(tmp_path_factory):
    """Wie ``gebaut``, aber mit allen zwanzig Features."""
    out = tmp_path_factory.mktemp("mql5v2")
    cfg = Config.load().with_overrides({
        "timeframe": "H1",
        "features": {"window": 8, "set": dict(V2_SCHALTER)},
    })
    assert len(cfg.resolved.features.active) == 20, cfg.resolved.features.active

    class _Eins:
        center = [0.0] * 20
        scale = [1.0] * 20
        columns = list(cfg.resolved.features.active)
        clip_sigma = cfg.features.clip.sigma
        kind = "robust"
        fit_rows = 0
        fit_start = "-"
        fit_end = "-"
        to_mqh = FeatureScaler.to_mqh

    header = out / "RLScaler.mqh"
    _Eins.to_mqh(_Eins(), header, resolved=cfg.resolved.features, window=8,
                 env=cfg.resolved.env)

    r = subprocess.run(
        ["bash", str(HARNESS / "build.sh"), str(header), str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"Build fehlgeschlagen:\n{r.stdout}\n{r.stderr}"
    return out / "rlfeatures", cfg, r.stdout


def _echte_bars(cfg, n=4000):
    from rlmt5.data import load_parquet, parquet_path

    p = parquet_path(ROOT / cfg.data.cache_dir, cfg.data.symbol, "H1", cfg.data.source)
    if not p.exists():
        pytest.skip("H1-Parquet fehlt - zuerst scripts/01_fetch_data.py")
    return load_parquet(p).iloc[:n]


def test_v2_header_declares_twenty_features(gebaut_v2):
    """RL_FEATURE_COUNT muss 20 sein, sonst prueft der Rest nichts."""
    _, cfg, _ = gebaut_v2
    kopf = (Path(gebaut_v2[0]).parent / "RLScaler.mqh").read_text(encoding="utf-8")
    assert "#define RL_FEATURE_COUNT 20" in kopf, (
        "Der exportierte Header kennt den zweiten Satz nicht"
    )


def test_every_v2_feature_matches_python_on_real_bars(gebaut_v2):
    """Alle zwanzig Features auf echten H1-Bars, jedes einzeln benannt."""
    binary, cfg, _ = gebaut_v2
    df = _echte_bars(cfg)

    warm, got, _ = _run(binary, df, 8)
    want = compute_features(df, cfg.resolved.features, cfg.features.set).to_numpy(float)
    assert got.shape == want.shape, f"{got.shape} gegen {want.shape}"

    start = cfg.resolved.features.warmup_bars
    fehler = []
    geprueft = []
    for k, name in enumerate(FEATURE_ORDER):
        a, b = got[start:, k], want[start:, k]
        m = np.isfinite(b)
        if not m.any():
            fehler.append(f"{name}: Python liefert nirgends ein Ergebnis")
            continue
        if not np.all(np.isfinite(a[m])):
            fehler.append(f"{name}: MQL5 liefert kein Ergebnis, wo Python eines hat")
            continue
        d = float(np.max(np.abs(a[m] - b[m])))
        rel = d / max(1e-12, float(np.max(np.abs(b[m]))))
        if d > 1e-9 and rel > 1e-9:
            fehler.append(f"{name}: max. Abweichung {d:.3g} (relativ {rel:.3g})")
        else:
            geprueft.append(name)
    assert not fehler, "\n".join(fehler)
    assert len(geprueft) == 20, f"nur {len(geprueft)} Features verglichen"


def test_time_features_are_not_constant(gebaut_v2):
    """hour_sin/cos und dow_sin/cos muessen sich tatsaechlich bewegen.

    Ein Zeitstempel, der im Harness als 0 ankommt, liefert vier konstante
    Spalten -- und die stimmen dann auf beiden Seiten ueberein, ohne dass
    etwas geprueft waere.
    """
    binary, cfg, _ = gebaut_v2
    df = _echte_bars(cfg, 500)
    _, got, _ = _run(binary, df, 8)

    for name in ("hour_sin", "hour_cos", "dow_sin", "dow_cos"):
        k = FEATURE_ORDER.index(name)
        spalte = got[cfg.resolved.features.warmup_bars:, k]
        spalte = spalte[np.isfinite(spalte)]
        if spalte.size == 0:
            spalte = got[:, k][np.isfinite(got[:, k])]
        assert spalte.size > 0, f"{name}: keine Werte"
        assert float(np.ptp(spalte)) > 1e-6, f"{name} ist konstant {spalte[0]}"
        assert np.all(np.abs(spalte) <= 1.0 + 1e-12), f"{name} ausserhalb [-1,1]"
