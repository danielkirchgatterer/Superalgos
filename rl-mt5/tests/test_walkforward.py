"""Walk-Forward: Fensterlage, Scaler je Fold, Report-Logik."""
import json

import numpy as np
import pytest

from rlmt5.config import Config
from rlmt5.splits import walk_forward_folds
from rlmt5.walkforward import FoldResult, WalkForwardReport


def _fold(number, *, agent_sharpe, agent_ret, bh_sharpe, bh_ret, rnd95=-1.0, trades=10):
    return FoldResult(
        number=number,
        train_start="2020-01-01", train_end="2021-01-01",
        test_start="2021-01-01", test_end="2021-04-01",
        train_bars=1000, test_bars=100,
        agent={"sharpe": agent_sharpe, "net_return": agent_ret, "n_trades": trades},
        buy_hold={"sharpe": bh_sharpe, "net_return": bh_ret, "n_trades": 1},
        buy_hold_gross={"sharpe": bh_sharpe, "net_return": bh_ret, "n_trades": 1},
        random_p95_sharpe=rnd95,
    )


# ---------------------------------------------------------------------------
# Scaler je Fold
# ---------------------------------------------------------------------------

def test_scaler_is_refitted_per_fold(synthetic_h1):
    """Der Scaler darf nicht ueber alle Folds hinweg derselbe sein.

    Ein global gefitteter Scaler traegt Lage und Streuung spaeterer Jahre in
    fruehere Folds. Das ist Leakage, die in keiner Kennzahl auffaellt --
    sie macht die Ergebnisse nur besser.
    """
    from rlmt5.features import FeatureScaler, compute_features

    cfg = Config.load().with_overrides({
        "timeframe": "H1",
        "walkforward": {"train_window": 400, "val_window": 100, "test_window": 100,
                        "step": 100, "purge": 5, "min_folds": 1,
                        "final_oos": {"fraction": 0.1}},
    })
    df = synthetic_h1
    folds = walk_forward_folds(len(df), cfg)
    assert len(folds) >= 2, "Test braucht mindestens zwei Folds"

    centers = []
    for fold in folds[:3]:
        feats = compute_features(df.iloc[fold.train.start:fold.train.end],
                                 cfg.resolved.features, cfg.features.set)
        sc = FeatureScaler.fit(feats, kind=cfg.features.scaler.kind,
                               clip_sigma=cfg.features.clip.sigma)
        centers.append(np.asarray(sc.center, dtype=np.float64).copy())

    # Verschiedene Trainingsfenster muessen verschiedene Zentren ergeben.
    assert not np.allclose(centers[0], centers[1]), (
        "Scaler-Zentrum identisch ueber zwei Folds - wurde global gefittet?"
    )


def test_scaler_fit_rows_match_fold_train_window(synthetic_h1):
    """Der Scaler darf nur auf dem Trainingsfenster des Folds fitten."""
    from rlmt5.features import FeatureScaler, compute_features

    cfg = Config.load().with_overrides({
        "timeframe": "H1",
        "walkforward": {"train_window": 400, "val_window": 100, "test_window": 100,
                        "step": 100, "purge": 5, "min_folds": 1,
                        "final_oos": {"fraction": 0.1}},
    })
    df = synthetic_h1
    fold = walk_forward_folds(len(df), cfg)[0]
    feats = compute_features(df.iloc[fold.train.start:fold.train.end],
                             cfg.resolved.features, cfg.features.set)
    sc = FeatureScaler.fit(feats, kind=cfg.features.scaler.kind,
                           clip_sigma=cfg.features.clip.sigma)
    # Nicht mehr Zeilen als das Trainingsfenster hat.
    assert sc.fit_rows <= fold.train.length
    assert sc.fit_rows > 0


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def test_summary_counts_folds_beating_benchmarks():
    rep = WalkForwardReport("H1", "pnl", "tickmill", "abc", 3, folds=[
        _fold(1, agent_sharpe=2.0, agent_ret=0.10, bh_sharpe=1.0, bh_ret=0.05, rnd95=0.5),
        _fold(2, agent_sharpe=-0.5, agent_ret=-0.02, bh_sharpe=1.0, bh_ret=0.05, rnd95=0.5),
        _fold(3, agent_sharpe=0.2, agent_ret=0.01, bh_sharpe=1.0, bh_ret=0.05, rnd95=0.5),
    ])
    s = rep.summary()
    assert s["n_folds"] == 3
    assert s["folds_positive"] == 2
    assert s["folds_beating_buy_hold"] == 1
    assert s["folds_beating_random_p95"] == 1
    assert s["agent_sharpe_median"] == pytest.approx(0.2)
    assert s["agent_return_total"] == pytest.approx(0.09)


def test_verdict_says_it_plainly_when_agent_loses():
    """Wenn der Agent Buy-and-Hold nicht schlaegt, muss das dastehen."""
    rep = WalkForwardReport("H1", "pnl", "tickmill", "abc", 4, folds=[
        _fold(i, agent_sharpe=0.1, agent_ret=0.001, bh_sharpe=2.0, bh_ret=0.20, rnd95=0.5)
        for i in range(1, 5)
    ])
    v = rep.verdict()
    assert "schlaegt Buy-and-Hold nach Kosten in nur 0 von 4" in v
    assert "nicht ueber dem 95-%-Quantil" in v


def test_verdict_flags_dispersion_larger_than_median():
    """Streuung groesser als der Median ist eine Warnung, kein Detail."""
    rep = WalkForwardReport("H1", "pnl", "tickmill", "abc", 3, folds=[
        _fold(1, agent_sharpe=3.0, agent_ret=0.20, bh_sharpe=0.1, bh_ret=0.01),
        _fold(2, agent_sharpe=-3.0, agent_ret=-0.20, bh_sharpe=0.1, bh_ret=0.01),
        _fold(3, agent_sharpe=0.2, agent_ret=0.01, bh_sharpe=0.1, bh_ret=0.01),
    ])
    v = rep.verdict()
    assert "Streuung der Sharpe ueber die Folds" in v


def test_table_shows_every_fold_next_to_benchmarks():
    rep = WalkForwardReport("H1", "pnl", "tickmill", "abc", 2, folds=[
        _fold(1, agent_sharpe=2.0, agent_ret=0.10, bh_sharpe=1.0, bh_ret=0.05, rnd95=0.5),
        _fold(2, agent_sharpe=-0.5, agent_ret=-0.02, bh_sharpe=1.0, bh_ret=0.05, rnd95=0.5),
    ])
    t = rep.table()
    assert "B&H Sh" in t and "Rnd 95% Sh" in t
    assert t.count("2021-01-01..2021-04-01") == 2
    assert "> B&H" in t


def test_report_json_roundtrip(tmp_path):
    rep = WalkForwardReport("H1", "penalized", "tickmill", "abc", 1, folds=[
        _fold(1, agent_sharpe=1.0, agent_ret=0.05, bh_sharpe=0.5, bh_ret=0.02),
    ])
    p = rep.to_json(tmp_path / "wf.json")
    d = json.loads(p.read_text())
    assert d["reward_kind"] == "penalized"
    assert d["summary"]["n_folds"] == 1
    assert d["folds"][0]["agent"]["sharpe"] == 1.0


def test_folds_do_not_touch_locked_oos(synthetic_h1):
    """Kein Fold darf in den gesperrten Block reichen."""
    from rlmt5.splits import final_oos_range

    cfg = Config.load().with_overrides({
        "timeframe": "H1",
        "walkforward": {"train_window": 400, "val_window": 100, "test_window": 100,
                        "step": 100, "purge": 5, "min_folds": 1,
                        "final_oos": {"fraction": 0.15, "locked": True}},
    })
    n = len(synthetic_h1)
    oos = final_oos_range(n, cfg)
    for fold in walk_forward_folds(n, cfg):
        for rng in (fold.train, fold.val, fold.test):
            assert rng.end <= oos.start, (
                f"Fold {fold.number} reicht bis {rng.end}, OOS beginnt bei {oos.start}"
            )
