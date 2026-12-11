"""Die kostenbewusste Schwelle e = k/(2m).

Geprueft wird die Herleitung selbst (gegen die geschlossene Form), die
Kausalitaet (die Schwelle auf Bar i sieht nichts aus der Zukunft), der
Horizontabschnitt im Trainingsfenster und das Verhalten an den Raendern:
wo m nicht bestimmbar ist, muss die Schwelle unendlich sein und die Politik
flach bleiben -- lieber flach als blind.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5 import costaware as ca
from rlmt5.config import Config
from rlmt5.costs import CostModel


# --------------------------------------------------------------- EdgeModel
def test_skalar_entspricht_der_irrfahrt_bei_gauss():
    """Bei Gauss-Returns muss der Skalar nahe sqrt(h)*sqrt(2/pi) liegen.

    Das ist die Probe auf die Rechnung: ATR wird hier als konstanter Anteil
    gesetzt, die Bewegung kommt aus einer Irrfahrt, und das Verhaeltnis muss
    die geschlossene Form treffen.
    """
    rng = np.random.default_rng(42)
    sigma = 0.01
    ret = rng.normal(0.0, sigma, 200_000)
    close = 50_000.0 * np.exp(np.cumsum(ret))
    # ATR so gesetzt, dass atr/close genau sigma ist.
    atr = sigma * close
    h = 6
    em = ca.fit_edge_model(close, atr, horizon=h, index_range=(0, len(close)))
    erwartet = (h ** 0.5) * (2.0 / np.pi) ** 0.5
    assert em.atr_to_move == pytest.approx(erwartet, rel=0.02), (
        f"{em.atr_to_move:.4f} statt {erwartet:.4f}")
    assert em.implied_sqrt_h == pytest.approx(h ** 0.5)


def test_horizont_wird_am_ende_abgeschnitten():
    """Die letzten h Bars des Fensters liegen ausserhalb und sind Leakage."""
    close = np.linspace(100.0, 200.0, 100)
    atr = np.full(100, 1.0)
    em = ca.fit_edge_model(close, atr, horizon=10, index_range=(0, 50))
    # Nur Bars 0..39 tragen bei: 40 Paare.
    assert em.n_train == 40


def test_leeres_fenster_wird_abgelehnt():
    close = np.linspace(100.0, 110.0, 20)
    atr = np.full(20, 1.0)
    with pytest.raises(ValueError, match="leer"):
        ca.fit_edge_model(close, atr, horizon=10, index_range=(0, 9))
    with pytest.raises(ValueError, match="horizon"):
        ca.fit_edge_model(close, atr, horizon=0, index_range=(0, 20))


def test_fit_nutzt_nur_das_fenster():
    """Was nach dem Fenster passiert, darf den Skalar nicht veraendern."""
    rng = np.random.default_rng(5)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))
    atr = 0.01 * close
    a = ca.fit_edge_model(close, atr, horizon=6, index_range=(0, 500))
    andere_close = close.copy()
    andere_close[500:] *= 10.0
    andere_atr = atr.copy()
    andere_atr[500:] *= 10.0
    b = ca.fit_edge_model(andere_close, andere_atr, horizon=6,
                          index_range=(0, 500))
    assert a.atr_to_move == pytest.approx(b.atr_to_move)


# ------------------------------------------------------------ Kostenanteil
def test_kostenanteil_entspricht_dem_kostenmodell():
    cfg = Config.load().with_overrides({"costs": {"profile": "tickmill_relativ"}})
    cm = CostModel(cfg.cost_profile)
    close = np.array([30_000.0, 60_000.0, 90_000.0])
    lots = 0.10
    k = ca.roundtrip_cost_fraction(cm, close, lots=lots)
    for j, p in enumerate(close):
        erwartet = (cm.transaction_cost(lots, float(p)).total * 2.0
                    / (lots * cm.contract_size * float(p)))
        assert k[j] == pytest.approx(erwartet)


def test_kostenanteil_beim_relativen_profil_ist_kursunabhaengig():
    cfg = Config.load().with_overrides({"costs": {"profile": "tickmill_relativ"}})
    cm = CostModel(cfg.cost_profile)
    k = ca.roundtrip_cost_fraction(cm, np.array([10_000.0, 100_000.0]),
                                   lots=0.10)
    assert k[0] == pytest.approx(k[1], rel=1e-9)


def test_kostenanteil_beim_festen_spread_faellt_mit_dem_kurs():
    cfg = Config.load().with_overrides({"costs": {"profile": "tickmill"}})
    cm = CostModel(cfg.cost_profile)
    k = ca.roundtrip_cost_fraction(cm, np.array([10_000.0, 100_000.0]),
                                   lots=0.10)
    assert k[0] > k[1] * 5, (
        "fester USD-Spread muesste bei niedrigem Kurs viel teurer sein")


def test_unbrauchbarer_kurs_wird_unendlich_teuer():
    cfg = Config.load()
    cm = CostModel(cfg.cost_profile)
    k = ca.roundtrip_cost_fraction(cm, np.array([0.0, -5.0, np.nan]), lots=0.1)
    assert np.isinf(k).all()


# --------------------------------------------------------- required_edge
def test_schwelle_entspricht_der_geschlossenen_form():
    k = np.array([0.0004, 0.0004])
    atr = np.array([500.0, 1000.0])
    close = np.array([50_000.0, 50_000.0])
    em = ca.EdgeModel(horizon=6, atr_to_move=2.0, n_train=1,
                      mean_atr_rel=0.01, mean_move=0.02)
    e = ca.required_edge(k, atr, close, em)
    for j in range(2):
        m = atr[j] / close[j] * 2.0
        assert e[j] == pytest.approx(k[j] / (2.0 * m))
    # Doppelte Volatilitaet halbiert die noetige Schwelle.
    assert e[1] == pytest.approx(e[0] / 2.0)


def test_schwelle_ist_kausal():
    """Die Schwelle auf Bar i haengt nur von Bar i ab."""
    rng = np.random.default_rng(9)
    close = 100.0 + np.cumsum(rng.normal(0, 1, 300))
    close = np.abs(close) + 50.0
    atr = 0.01 * close
    k = np.full(300, 0.0004)
    em = ca.EdgeModel(6, 2.0, 1, 0.01, 0.02)
    e = ca.required_edge(k, atr, close, em)
    for schnitt in (50, 150, 250):
        c2, a2 = close.copy(), atr.copy()
        c2[schnitt:] *= 3.0
        a2[schnitt:] *= 7.0
        e2 = ca.required_edge(k, a2, c2, em)
        assert np.array_equal(e[:schnitt], e2[:schnitt])


def test_ohne_volatilitaet_wird_nicht_gehandelt():
    em = ca.EdgeModel(6, 2.0, 1, 0.01, 0.02)
    e = ca.required_edge(np.array([0.0004, 0.0004, 0.0004]),
                         np.array([0.0, np.nan, -1.0]),
                         np.array([50_000.0] * 3), em)
    assert np.isinf(e).all()
    act = ca.actions_from_probability(np.array([0.99, 0.01, 0.99]), e)
    assert (act == ca.FLAT).all(), "unendliche Schwelle muesste flach halten"


def test_schwelle_lehnt_falsche_formen_ab():
    em = ca.EdgeModel(6, 2.0, 1, 0.01, 0.02)
    with pytest.raises(ValueError, match="Formen"):
        ca.required_edge(np.zeros(3), np.zeros(2), np.zeros(3), em)


# --------------------------------------------------- actions_from_probability
def test_aktionen_an_der_schwelle():
    p = np.array([0.52, 0.48, 0.50, 0.60, 0.40])
    e = np.full(5, 0.02)
    act = ca.actions_from_probability(p, e)
    # Genau auf der Schwelle wird NICHT gehandelt: strikt groesser/kleiner.
    assert act.tolist() == [ca.FLAT, ca.FLAT, ca.FLAT, ca.LONG, ca.SHORT]


def test_hoehere_schwelle_handelt_nie_mehr():
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 1, 5000)
    niedrig = ca.actions_from_probability(p, np.full(5000, 0.01))
    hoch = ca.actions_from_probability(p, np.full(5000, 0.20))
    assert (hoch != ca.FLAT).sum() <= (niedrig != ca.FLAT).sum()
    # Wo die hohe Schwelle handelt, handelt die niedrige gleich.
    offen = hoch != ca.FLAT
    assert np.array_equal(hoch[offen], niedrig[offen])


def test_aktionen_lehnen_falsche_formen_ab():
    with pytest.raises(ValueError, match="Formen"):
        ca.actions_from_probability(np.zeros(3), np.zeros(4))


# ------------------------------------------------------------ probabilities
def test_unbrauchbare_zeilen_werden_neutral():
    class Immer:
        def predict_proba(self, x):
            return np.column_stack([np.zeros(len(x)), np.full(len(x), 0.9)])
    f = np.ones((4, 3))
    f[1, 0] = np.nan
    p = ca.probabilities(Immer(), f)
    assert p[1] == 0.5, "unbrauchbare Zeile muesste neutral sein"
    assert (np.delete(p, 1) == 0.9).all()
    p2 = ca.probabilities(Immer(), np.ones((4, 3)),
                          valid=np.array([True, True, False, True]))
    assert p2[2] == 0.5


def test_neutrale_wahrscheinlichkeit_haelt_flach():
    p = np.full(5, 0.5)
    for schwelle in (0.0, 0.01, 0.5):
        act = ca.actions_from_probability(p, np.full(5, schwelle))
        assert (act == ca.FLAT).all()
