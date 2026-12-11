"""Rauchtest fuer den Ensemble-Pfad in ``run_fold``.

Prueft die Stelle, an der ``run_fold`` zusaetzlich zum ausgewaehlten Seed
das Ensemble ueber ALLE Seeds messen soll - winziges Dataset, wenige
Schritte, keine Aussage ueber Lernqualitaet.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from rlmt5.config import Config
from rlmt5.splits import Fold, Range
from rlmt5.walkforward import run_fold


@pytest.fixture
def winzige_cfg():
    cfg = Config.load("config/config.yaml")
    return cfg.with_overrides({
        "training": {
            "total_timesteps": 256,
            "hyperparams": {"n_steps": 64, "batch_size": 32},
            "early_stopping": {"eval_freq_bars": "5d", "n_eval_episodes": 1,
                               "patience_evals": 2, "smoothing": 1},
        },
        "env": {"episode": {"length": "5d", "min_start_offset": "1d"}},
    })


def _fold(n):
    """Train / Val / Test ohne Purge, damit 1440 H1-Bars reichen."""
    warm = 200
    rest = n - warm
    a = warm + int(rest * 0.6)
    b = warm + int(rest * 0.8)
    return Fold(number=0, train=Range(warm, a), val=Range(a, b), test=Range(b, n))


def test_ensemble_wird_zusaetzlich_gemessen(winzige_cfg, synthetic_h1, tmp_path):
    cfg = winzige_cfg
    n = len(synthetic_h1)
    fr = run_fold(_fold(n), synthetic_h1, cfg, seeds=[1, 2],
                  out_dir=tmp_path, verbose=0)

    assert fr.agent, "Auswahl-Messung fehlt"
    assert fr.agent_ensemble, "Ensemble-Messung fehlt"
    assert fr.ensemble_mode == "mean_prob"
    assert fr.ensemble_n_models == 2
    assert np.isfinite(fr.ensemble_sharpe)
    # Beide Messungen laufen durch denselben evaluate_model-Pfad, also
    # muessen sie dieselben Felder tragen.
    assert set(fr.agent) == set(fr.agent_ensemble)


def test_ein_seed_wird_nicht_doppelt_gemessen(winzige_cfg, synthetic_h1, tmp_path):
    """Bei k=1 waere das Ensemble identisch - dann bleibt es leer."""
    n = len(synthetic_h1)
    fr = run_fold(_fold(n), synthetic_h1, winzige_cfg, seeds=[1],
                  out_dir=tmp_path, verbose=0)
    assert fr.agent
    assert fr.agent_ensemble == {}
    assert fr.ensemble_n_models == 0


def test_ensemble_abschaltbar(winzige_cfg, synthetic_h1, tmp_path):
    cfg = winzige_cfg.with_overrides({"evaluation": {"ensemble_mode": ""}})
    n = len(synthetic_h1)
    fr = run_fold(_fold(n), synthetic_h1, cfg, seeds=[1, 2],
                  out_dir=tmp_path, verbose=0)
    assert fr.agent
    assert fr.agent_ensemble == {}
