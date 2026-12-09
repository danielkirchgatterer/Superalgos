"""Zeitliche Aufteilung: OOS-Sperre, Purge, Fold-Disjunktheit.

Das sind die Akzeptanzkriterien aus docs/PLAN.md fuer P5.
"""
import pytest

from rlmt5.config import Config
from rlmt5.splits import (
    OOSLockedError,
    Range,
    assert_oos_untouched,
    development_range,
    final_oos_range,
    simple_train_val_split,
    walk_forward_folds,
)

N = 81_125          # entspricht der geladenen H1-Historie


@pytest.fixture
def cfg():
    return Config.load()


def test_oos_block_is_last_fraction(cfg):
    oos = final_oos_range(N, cfg)
    assert oos is not None
    assert oos.end == N
    assert oos.length == pytest.approx(N * cfg.walkforward.final_oos.fraction, rel=0.01)


def test_development_range_ends_before_oos_with_purge(cfg):
    oos = final_oos_range(N, cfg)
    dev = development_range(N, cfg)
    purge = cfg.resolved.walkforward.purge
    assert dev.end == oos.start - purge
    assert dev.start == 0


def test_no_fold_touches_locked_oos(cfg):
    """Kein Index eines Train-, Val- oder Test-Fensters liegt im OOS-Block."""
    assert cfg.walkforward.final_oos.locked, "Der OOS-Block muss im Repo gesperrt sein"
    oos = final_oos_range(N, cfg)
    folds = walk_forward_folds(N, cfg)
    assert folds
    for fold in folds:
        for rng in (fold.train, fold.val, fold.test):
            assert rng.end <= oos.start, (
                f"Fold {fold.number} reicht bis {rng.end}, OOS beginnt bei {oos.start}"
            )
            for index in (rng.start, rng.end - 1):
                assert not (oos.start <= index < oos.end)


def test_assert_oos_untouched_raises_on_overlap(cfg):
    oos = final_oos_range(N, cfg)
    with pytest.raises(OOSLockedError, match="gesperrten"):
        assert_oos_untouched([Range(oos.start - 10, oos.start + 10)], N, cfg)


def test_assert_oos_untouched_allows_after_unlock(cfg):
    unlocked = cfg.with_overrides({"walkforward": {"final_oos": {"locked": False}}})
    oos = final_oos_range(N, unlocked)
    assert_oos_untouched([Range(oos.start, oos.end)], N, unlocked)   # kein Fehler


def test_purge_gap_between_windows(cfg):
    purge = cfg.resolved.walkforward.purge
    assert purge > 0, "Ohne Purge teilen sich benachbarte Fenster die Indikator-Rueckschau"
    for fold in walk_forward_folds(N, cfg):
        assert fold.val.start - fold.train.end == purge
        assert fold.test.start - fold.val.end == purge


def test_windows_within_a_fold_are_disjoint(cfg):
    for fold in walk_forward_folds(N, cfg):
        assert fold.train.end < fold.val.start < fold.val.end < fold.test.start < fold.test.end


def test_test_windows_of_consecutive_folds_do_not_overlap(cfg):
    """Mit step == test_window decken die Testfenster die Historie luckenlos ab."""
    folds = walk_forward_folds(N, cfg)
    wf = cfg.resolved.walkforward
    assert wf.step == wf.test_window, "Diese Zusicherung gilt nur bei step == test_window"
    for a, b in zip(folds[:-1], folds[1:]):
        assert b.test.start == a.test.end, (
            f"Testfenster {a.number} endet {a.test.end}, {b.number} beginnt {b.test.start}"
        )


def test_folds_roll_forward_by_step(cfg):
    folds = walk_forward_folds(N, cfg)
    step = cfg.resolved.walkforward.step
    for a, b in zip(folds[:-1], folds[1:]):
        assert b.train.start - a.train.start == step
        assert b.train.end > a.train.end


def test_training_data_always_precedes_test_data(cfg):
    for fold in walk_forward_folds(N, cfg):
        assert fold.train.end <= fold.test.start
        assert fold.val.end <= fold.test.start


def test_fold_membership_lookup(cfg):
    fold = walk_forward_folds(N, cfg)[0]
    assert fold.contains(fold.train.start) == "train"
    assert fold.contains(fold.val.start) == "val"
    assert fold.contains(fold.test.start) == "test"
    assert fold.contains(fold.train.end) is None      # liegt im Purge


def test_min_folds_enforced(cfg):
    """Zu wenig Historie fuehrt zu einem Fehler mit konkretem Hinweis."""
    with pytest.raises(ValueError, match="Walk-Forward-Folds moeglich"):
        walk_forward_folds(5_000, cfg)


def test_simple_split_respects_purge_and_oos(cfg):
    train, val = simple_train_val_split(N, cfg, val_fraction=0.2)
    dev = development_range(N, cfg)
    purge = cfg.resolved.walkforward.purge
    assert train.start == dev.start
    assert val.end == dev.end
    assert val.start - train.end == purge
    assert train.length > 0 and val.length > 0


def test_split_scales_with_timeframe(cfg):
    """Dieselbe Historie in Jahren ergibt auf jedem TF dieselbe Aufteilung in Jahren."""
    years = {}
    for name, bars in (("H1", 81_125), ("H4", 20_293), ("D1", 3_385)):
        c = cfg.with_overrides({"timeframe": name})
        folds = walk_forward_folds(bars, c)
        per_year = c.resolved.bars_per_year
        years[name] = (folds[0].train.length / per_year, folds[0].test.length / per_year,
                       len(folds))
    h1_train, h1_test, _ = years["H1"]
    for name, (tr, te, _) in years.items():
        assert tr == pytest.approx(h1_train, rel=0.02), f"{name}: Trainingsfenster weicht ab"
        assert te == pytest.approx(h1_test, rel=0.02), f"{name}: Testfenster weicht ab"


def test_oos_can_be_disabled(cfg):
    c = cfg.with_overrides({"walkforward": {"final_oos": {"enabled": False}}})
    assert final_oos_range(N, c) is None
    assert development_range(N, c) == Range(0, N)
