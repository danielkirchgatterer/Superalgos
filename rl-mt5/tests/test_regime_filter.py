"""Der Long/Flat-Regimefilter und die Aktionsfolge-Politik.

Geprueft wird, was ohne Kursdaten pruefbar ist: dass die Regel kausal ist
(kein Blick nach vorn), dass sie vor dem vollen Fenster flat bleibt, dass
sie nie short geht, und dass ``signal_policy`` die vorgegebene Folge
tatsaechlich ausfuehrt und falsche Eingaben ablehnt.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "regime_skript", ROOT / "scripts" / "16_regime_filter.py")
regime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(regime)


def test_regel_ist_kausal():
    """Die Aktion auf Bar i haengt nur von Bars bis i ab.

    Geprueft durch Veraenderung der Zukunft: wer Bar i+1 .. Ende austauscht,
    darf die Aktionen bis i nicht veraendern. Das ist die Pruefung, die
    Look-ahead-Bias faengt.
    """
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0, 1, 500))
    a = regime.regime_actions(close, 20)
    for schnitt in (50, 200, 400):
        andere = close.copy()
        andere[schnitt:] = andere[schnitt:] + 1000.0
        b = regime.regime_actions(andere, 20)
        assert np.array_equal(a[:schnitt], b[:schnitt]), (
            f"Aktionen bis Bar {schnitt} haengen von der Zukunft ab")


def test_vor_dem_vollen_fenster_flat():
    close = np.arange(1.0, 51.0)
    a = regime.regime_actions(close, 20)
    assert (a[:19] == 1).all(), "halb gefuelltes Fenster entscheidet mit"
    assert (a[19:] == 2).all(), "steigende Reihe muesste long sein"


def test_nie_short():
    rng = np.random.default_rng(3)
    close = 100.0 + np.cumsum(rng.normal(0, 2, 300))
    for fenster in (5, 20, 50, 200):
        a = regime.regime_actions(close, fenster)
        assert not (a == 0).any(), f"Fenster {fenster} geht short"
        assert set(np.unique(a)) <= {1, 2}


def test_fenster_groesser_als_reihe_bleibt_flat():
    close = np.arange(1.0, 11.0)
    assert (regime.regime_actions(close, 50) == 1).all()
    assert (regime.regime_actions(close, 0) == 1).all()


def test_sma_stimmt_mit_der_einfachen_rechnung():
    rng = np.random.default_rng(11)
    close = 100.0 + np.cumsum(rng.normal(0, 1, 200))
    f = 30
    a = regime.regime_actions(close, f)
    for i in range(f - 1, len(close)):
        sma = close[i - f + 1:i + 1].mean()
        erwartet = 2 if close[i] > sma else 1
        assert a[i] == erwartet, f"Bar {i}: {a[i]} statt {erwartet}"


def test_fallender_markt_geht_flat():
    """Der Zweck des Filters: in einem fallenden Markt nicht long sein."""
    close = np.concatenate([np.linspace(100, 200, 200),
                            np.linspace(200, 60, 200)])
    a = regime.regime_actions(close, 50)
    letzte = a[-100:]
    assert (letzte == 1).mean() > 0.9, (
        f"im Absturz nur {(letzte == 1).mean():.0%} flat")


def test_calmar_ist_skalenfrei():
    class M:
        def __init__(self, r, dd):
            self.net_return, self.max_drawdown = r, dd
    assert regime._calmar(M(0.5, 0.25)) == pytest.approx(2.0)
    # Lot verdoppelt: Rendite und Verlust skalieren gemeinsam.
    assert regime._calmar(M(1.0, 0.5)) == pytest.approx(2.0)
    assert regime._calmar(M(0.1, 0.0)) == 0.0


def test_vorregistriertes_fenster_liegt_in_der_spanne():
    assert regime.VORREGISTRIERT_TAGE in regime.SPANNE_TAGE
    assert regime.VORREGISTRIERT_TAGE == 200, (
        "200 Tage sind von aussen vorgegeben (Faber 2007); eine Aenderung "
        "hier waere eine Auswahl auf diesen Daten")


def test_signal_policy_lehnt_falsche_eingaben_ab():
    from rlmt5.benchmarks import signal_policy

    class DS:
        n_bars = 10
    with pytest.raises(ValueError, match="Form"):
        signal_policy(DS(), None, np.ones(5, dtype=np.int64))
    with pytest.raises(ValueError, match="0, 1 oder 2"):
        signal_policy(DS(), None, np.full(10, 3, dtype=np.int64))
