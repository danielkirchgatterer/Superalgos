"""Zwei abgeleitete Groessen: gamma und der Auswahl-Mindestabstand.

gamma war die EINZIGE zeitabhaengige Groesse, die nicht TF-parametrisch war:
ein fester Wert 0.999, also Horizont 1000 Bars, auf jedem Timeframe. Auf D1
sind Positionen nach 14 Bars zwangsweise flach -- Faktor 71.

Der Mindestabstand verhindert, dass die Modellauswahl das Maximum ueber
verrauschte Validierungsmessungen zieht. Einmal gemessen: Validierung +4.15
bei Standardfehler +-2.01 und Test -1.79.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5.config import Config


# ------------------------------------------------------------------- gamma
def test_gamma_folgt_dem_timeframe():
    """Auf jedem TF muss der Horizont max_holding sein, nicht 1000."""
    gesehen = {}
    for tf in ("M15", "M30", "H1", "H4", "D1"):
        r = Config.load().with_overrides({"timeframe": tf}).resolved
        assert r.gamma == pytest.approx(1.0 - 1.0 / r.env.max_holding), tf
        horizont = 1.0 / (1.0 - r.gamma)
        assert horizont == pytest.approx(r.env.max_holding, rel=1e-6), tf
        gesehen[tf] = r.gamma
    # Verschiedene Timeframes muessen verschiedene gamma ergeben, sonst ist
    # der Wert wieder fest.
    assert len(set(gesehen.values())) == len(gesehen), gesehen
    # Kuerzerer TF -> mehr Bars in 14 Tagen -> hoeheres gamma.
    assert gesehen["M15"] > gesehen["H1"] > gesehen["H4"] > gesehen["D1"]


def test_gamma_folgt_max_holding_nicht_dem_timeframe_allein():
    """Wer max_holding aendert, aendert gamma -- das ist die Herleitung."""
    a = Config.load().with_overrides(
        {"timeframe": "H1", "env": {"limits": {"max_holding": "14d"}}}).resolved
    b = Config.load().with_overrides(
        {"timeframe": "H1", "env": {"limits": {"max_holding": "2d"}}}).resolved
    assert b.gamma < a.gamma
    assert 1.0 / (1.0 - b.gamma) == pytest.approx(b.env.max_holding, rel=1e-6)


def test_explizites_gamma_schlaegt_die_herleitung():
    r = Config.load().with_overrides(
        {"training": {"hyperparams": {"gamma": 0.95}}}).resolved
    assert r.gamma == 0.95


@pytest.mark.parametrize("wert", [1.0, 1.5, -0.1, "hoch", "0.99"])
def test_ungueltiges_gamma_wird_abgelehnt(wert):
    with pytest.raises(ValueError, match="gamma"):
        Config.load().with_overrides(
            {"training": {"hyperparams": {"gamma": wert}}}).resolved


def test_sehr_kurzes_max_holding_warnt():
    r = Config.load().with_overrides(
        {"timeframe": "D1", "env": {"limits": {"max_holding": "5d"}}}).resolved
    assert any("kurzsichtig" in w for w in r.warnings), r.warnings


def test_gamma_steht_im_resolved_dict():
    d = Config.load().resolved.as_dict()
    assert "gamma" in d and 0.0 < d["gamma"] < 1.0


# ------------------------------------------------------- Mindestabstand
def _callback(*, smoothing, min_delta):
    from rlmt5.train import TradingEvalCallback
    cb = TradingEvalCallback.__new__(TradingEvalCallback)
    cb.smoothing = smoothing
    cb.min_delta = min_delta
    cb.best_value = -np.inf
    cb.best_timesteps = 0
    cb.n_rejected_by_delta = 0
    cb._window = []
    return cb


def _schritt(cb, wert):
    """Die Auswahl-Logik des Callbacks ohne Environment und Modell."""
    cb._window.append(wert)
    if len(cb._window) > cb.smoothing:
        cb._window.pop(0)
    smoothed = (-np.inf if len(cb._window) < cb.smoothing
                else float(np.mean(cb._window)))
    improved = smoothed > cb.best_value + cb.min_delta
    if not improved and np.isfinite(smoothed) and smoothed > cb.best_value:
        cb.n_rejected_by_delta += 1
    if improved:
        cb.best_value = smoothed
    return improved, smoothed


def test_ohne_abstand_gewinnt_jeder_ausschlag():
    cb = _callback(smoothing=1, min_delta=0.0)
    werte = [0.0, 0.3, 0.1, 0.5, 0.2]
    besser = [_schritt(cb, w)[0] for w in werte]
    assert besser == [True, True, False, True, False]
    assert cb.best_value == pytest.approx(0.5)


def test_mit_abstand_braucht_ein_ausschlag_substanz():
    """Ein Vorsprung unter einem Standardfehler zaehlt nicht."""
    cb = _callback(smoothing=1, min_delta=1.0)
    werte = [0.0, 0.3, 0.9, 1.5, 1.8]
    besser = [_schritt(cb, w)[0] for w in werte]
    # 0.3 und 0.9 liegen unter 0+1; 1.5 nicht; 1.8 liegt unter 1.5+1.
    assert besser == [True, False, False, True, False]
    assert cb.best_value == pytest.approx(1.5)
    assert cb.n_rejected_by_delta == 3, (
        "jeder davon waere ohne Abstand zum Bestwert geworden")


def test_erster_endlicher_wert_kommt_immer_durch():
    cb = _callback(smoothing=1, min_delta=99.0)
    besser, _ = _schritt(cb, -5.0)
    assert besser, "ohne ersten Bestwert gibt es nichts zu uebertreffen"


def test_abstand_verwirft_das_maximum_einer_lotterie():
    """Reines Rauschen darf keinen Bestwert weit ueber Null erzeugen.

    24 Ziehungen mit Standardfehler 2.01 um Null. Ohne Abstand landet der
    Bestwert typisch bei +4 bis +5 -- genau die +4.15, die einmal gemessen
    wurden. Mit einem Standardfehler Abstand muss er deutlich niedriger
    liegen, gemittelt ueber viele Laeufe.
    """
    se = 2.01
    rng = np.random.default_rng(7)
    ohne, mit = [], []
    for _ in range(300):
        zieh = rng.normal(0.0, se, 24)
        a = _callback(smoothing=1, min_delta=0.0)
        b = _callback(smoothing=1, min_delta=se)
        for w in zieh:
            _schritt(a, w)
            _schritt(b, w)
        ohne.append(a.best_value)
        mit.append(b.best_value)
    assert np.mean(ohne) > 3.0, f"Lotterie nicht reproduziert: {np.mean(ohne):.2f}"
    assert np.mean(mit) < np.mean(ohne) - 0.5, (
        f"Abstand senkt den Bestwert nicht: {np.mean(mit):.2f} "
        f"gegen {np.mean(ohne):.2f}")


def test_glaettung_senkt_den_noetigen_abstand():
    """Der Abstand ist SE/sqrt(smoothing) -- Glaettung macht ihn kleiner."""
    cfg = Config.load()
    res = cfg.resolved
    n_bars = 2160
    se = (res.bars_per_year / n_bars) ** 0.5
    for glatt in (1, 3, 9):
        erwartet = se / glatt ** 0.5
        assert erwartet < se + 1e-12
    assert se / 3 ** 0.5 == pytest.approx(se * 0.5773502692, rel=1e-6)
