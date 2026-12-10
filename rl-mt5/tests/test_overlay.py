"""Das Overlay: Regimefilter als Risikobudget ueber dem Modell.

Die wichtigste Pruefung ist die Gleichheit: die vorab berechnete
Aktionsfolge des Klassifikators muss exakt das liefern, was ein Durchlauf
im Environment liefert. Haelt das nicht, rechnet das Overlay auf etwas
anderem als das gemessene Modell.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5 import overlay
from rlmt5.benchmarks import signal_policy
from rlmt5.config import Config
from rlmt5.dataset import build_dataset
from rlmt5.features import FeatureScaler, compute_features
from rlmt5.supervised import (ClassifierPolicy, evaluate_classifier,
                              fit_classifier, tradeable_target)


@pytest.fixture
def cfg():
    return Config.load()


@pytest.fixture
def dataset(synthetic_h1, cfg):
    feats = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    scaler = FeatureScaler.fit(feats, kind=cfg.features.scaler.kind)
    return build_dataset(synthetic_h1, cfg, scaler)


# ---------------------------------------------------------------- Gleichheit
def test_aktionsfolge_entspricht_dem_env_durchlauf(dataset, cfg, synthetic_h1):
    """classifier_actions + signal_policy == evaluate_classifier.

    ``ClassifierPolicy`` liest nur die letzte Feature-Zeile, ihre Aktion
    haengt also nicht vom Zustand ab. Genau darauf beruht das Overlay.
    """
    ziel = tradeable_target(synthetic_h1, horizon=1)
    n = dataset.n_bars
    fit = fit_classifier(dataset, ziel, index_range=(0, int(n * 0.6)),
                         kind="logreg")
    test = dataset.slice(int(n * 0.6), n)

    ueber_env = evaluate_classifier(fit, test, cfg, threshold=0.0)
    act = overlay.classifier_actions(fit.model, test.features,
                                     threshold=0.0, valid=test.valid)
    ueber_folge = signal_policy(test, cfg, act)

    assert ueber_folge.n_trades == ueber_env.n_trades
    assert ueber_folge.net_return == pytest.approx(ueber_env.net_return,
                                                   rel=1e-9, abs=1e-12)
    assert ueber_folge.sharpe == pytest.approx(ueber_env.sharpe,
                                               rel=1e-9, abs=1e-12)


def test_aktionen_stimmen_bar_fuer_bar(dataset, synthetic_h1):
    """Jede einzelne Aktion muss der Policy-Entscheidung entsprechen."""
    ziel = tradeable_target(synthetic_h1, horizon=1)
    n = dataset.n_bars
    fit = fit_classifier(dataset, ziel, index_range=(0, int(n * 0.6)),
                         kind="logreg")
    pol = ClassifierPolicy(model=fit.model,
                           window=dataset.features.shape[0] and 1 or 1,
                           n_features=dataset.n_features, threshold=0.05)
    # Fenster 1: die Beobachtung ist dann genau eine Feature-Zeile.
    act = overlay.classifier_actions(fit.model, dataset.features,
                                     threshold=0.05, valid=dataset.valid)
    for i in range(0, dataset.n_bars, 37):
        if not dataset.valid[i] or not np.isfinite(dataset.features[i]).all():
            assert act[i] == overlay.FLAT
            continue
        erwartet, _ = pol.predict(dataset.features[i])
        assert act[i] == int(erwartet), f"Bar {i}"


# ------------------------------------------------------------ Regimerichtung
def test_regime_direction_ist_kausal():
    rng = np.random.default_rng(13)
    close = 100.0 + np.cumsum(rng.normal(0, 1, 400))
    a = overlay.regime_direction(close, 30)
    for schnitt in (60, 200, 350):
        andere = close.copy()
        andere[schnitt:] += 500.0
        b = overlay.regime_direction(andere, 30)
        assert np.array_equal(a[:schnitt], b[:schnitt])


def test_regime_direction_zeigt_short_unter_dem_sma():
    close = np.concatenate([np.linspace(100, 200, 100),
                            np.linspace(200, 50, 100)])
    r = overlay.regime_direction(close, 30)
    assert r[29:99].tolist().count(overlay.LONG) > 60
    assert (r[-50:] == overlay.SHORT).mean() > 0.9


def test_regime_direction_flat_vor_dem_vollen_fenster():
    close = np.arange(1.0, 60.0)
    r = overlay.regime_direction(close, 20)
    assert (r[:19] == overlay.FLAT).all()


# ----------------------------------------------------------------- Regeln
def test_agreement_nimmt_risiko_nur_weg():
    rng = np.random.default_rng(1)
    m = rng.choice([0, 1, 2], size=2000).astype(np.int64)
    r = rng.choice([0, 1, 2], size=2000).astype(np.int64)
    a = overlay.combine_agreement(m, r)
    assert overlay.exposure(a) <= overlay.exposure(m) + 1e-12
    # Wo das Overlay eine Position haelt, haelt das Modell dieselbe.
    offen = a != overlay.FLAT
    assert np.array_equal(a[offen], m[offen])


def test_agreement_dreht_keine_richtung():
    m = np.array([2, 0, 2, 0], dtype=np.int64)
    r = np.array([0, 2, 2, 0], dtype=np.int64)
    a = overlay.combine_agreement(m, r)
    assert a.tolist() == [1, 1, 2, 0]


def test_veto_long_laesst_shorts_stehen():
    m = np.array([2, 0, 2, 0], dtype=np.int64)
    r = np.array([0, 2, 2, 0], dtype=np.int64)
    assert overlay.combine_veto_long(m, r).tolist() == [1, 0, 2, 0]


def test_model_only_aendert_nichts():
    rng = np.random.default_rng(2)
    m = rng.choice([0, 1, 2], size=100).astype(np.int64)
    r = rng.choice([0, 1, 2], size=100).astype(np.int64)
    assert np.array_equal(overlay.combine_model_only(m, r), m)


def test_regeln_lehnen_falsche_eingaben_ab():
    m = np.array([0, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="Formen"):
        overlay.combine_agreement(m, np.array([0, 1], dtype=np.int64))
    with pytest.raises(ValueError, match="0, 1 oder 2"):
        overlay.combine_agreement(m, np.array([0, 1, 7], dtype=np.int64))


def test_vorregistrierte_regel_ist_agreement():
    assert overlay.PREREGISTERED == "agreement"
    assert set(overlay.COMBINERS) == {"agreement", "veto_long", "model_only"}


def test_ungueltige_zeilen_werden_flat():
    class Immer:
        def predict_proba(self, x):
            return np.column_stack([np.zeros(len(x)), np.ones(len(x))])
    f = np.ones((5, 3))
    f[2, 1] = np.nan
    act = overlay.classifier_actions(Immer(), f)
    assert act[2] == overlay.FLAT
    assert (np.delete(act, 2) == overlay.LONG).all()
    gueltig = np.array([True, True, True, False, True])
    act2 = overlay.classifier_actions(Immer(), np.ones((5, 3)), valid=gueltig)
    assert act2[3] == overlay.FLAT
