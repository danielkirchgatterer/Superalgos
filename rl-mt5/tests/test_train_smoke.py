"""Rauchtest: ``train()`` laeuft wirklich durch.

WARUM DIESER TEST EXISTIERT

Ein Umbau an der Berechnung von ``min_delta`` hat eine Variable in einen
Zweig verschoben, die weiter unten noch gebraucht wurde. Der Fehler
(``UnboundLocalError``) kam durch 380 Tests und fiel erst beim Start
eines mehrstuendigen Laufs auf - weil kein Test ``train()`` so weit
aufrief, dass der Callback gebaut wird.

Dieser Test ist absichtlich klein (wenige Schritte, winziges Dataset).
Er prueft keine Lernqualitaet, nur dass der Pfad von der Config bis zum
fertigen Modell ohne Ausnahme durchlaeuft - fuer beide Varianten von
``min_delta`` und fuer beide ``gamma``-Quellen.
"""

from __future__ import annotations

import pytest

pytest.importorskip("stable_baselines3")

from rlmt5.config import Config
from rlmt5.dataset import build_dataset
from rlmt5.features import FeatureScaler, compute_features
from rlmt5.train import train


@pytest.fixture
def winziges_setup(synthetic_h1, tmp_path):
    cfg = Config.load("config/config.yaml")
    cfg = cfg.with_overrides({
        "training": {
            "total_timesteps": 256,
            "hyperparams": {"n_steps": 64, "batch_size": 32},
            "early_stopping": {"eval_freq_bars": "5d", "n_eval_episodes": 1,
                               "patience_evals": 2, "smoothing": 1},
        },
        "env": {"episode": {"length": "5d", "min_start_offset": "1d"}},
    })
    n = len(synthetic_h1)
    schnitt = int(n * 0.7)
    # Scaler NUR auf dem Trainingsfenster fitten (kein Leakage).
    feats_train = compute_features(synthetic_h1.iloc[:schnitt], cfg.resolved.features,
                                   cfg.features.set)
    scaler = FeatureScaler.fit(feats_train, kind=cfg.features.scaler.kind,
                                      clip_sigma=cfg.features.clip.sigma)
    full = build_dataset(synthetic_h1, cfg, scaler)
    return cfg, full.slice(0, schnitt), full.slice(schnitt, n), tmp_path


@pytest.mark.parametrize("min_delta", [0.0, "auto", 0.5])
def test_train_laeuft_mit_jedem_min_delta(winziges_setup, min_delta):
    cfg, train_ds, val_ds, out = winziges_setup
    cfg = cfg.with_overrides(
        {"training": {"early_stopping": {"min_delta": min_delta}}})
    tr = train(cfg, train_ds, val_ds, seed=1, out_dir=out, tag="smoke", verbose=0)
    assert tr.model_path is not None
    if min_delta == "auto":
        assert tr.selection_min_delta > 0.0
    else:
        assert tr.selection_min_delta == pytest.approx(float(min_delta))


@pytest.mark.parametrize("gamma", ["auto", 0.95])
def test_train_laeuft_mit_beiden_gamma_quellen(winziges_setup, gamma):
    cfg, train_ds, val_ds, out = winziges_setup
    cfg = cfg.with_overrides({"training": {"hyperparams": {"gamma": gamma}}})
    tr = train(cfg, train_ds, val_ds, seed=1, out_dir=out, tag="smoke", verbose=0)
    assert tr.model_path is not None
