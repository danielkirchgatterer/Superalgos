"""Dataset-Aufbau, Segmentierung und Benchmarks."""
import numpy as np
import pytest

from rlmt5.benchmarks import (
    BENCHMARK_OVERRIDES,
    buy_and_hold,
    constant_policy,
    merge_records,
    price_return,
    random_policy,
    zero_cost_profile,
)
from rlmt5.config import Config, CostProfile
from rlmt5.data_quality import Segment
from rlmt5.dataset import build_dataset
from rlmt5.features import FeatureScaler, compute_features


@pytest.fixture
def cfg():
    return Config.load()


@pytest.fixture
def dataset(synthetic_h1, cfg):
    feats = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    scaler = FeatureScaler.fit(feats.iloc[:700])
    return build_dataset(synthetic_h1, cfg, scaler)


# ---------------------------------------------------------------- Dataset
def test_dataset_shapes_consistent(dataset, synthetic_h1):
    n = len(synthetic_h1)
    assert dataset.n_bars == n
    assert dataset.features.shape[0] == n
    for arr in (dataset.open_, dataset.high, dataset.low, dataset.close,
                dataset.atr, dataset.rollovers, dataset.valid):
        assert len(arr) == n


def test_dataset_features_are_finite(dataset):
    assert np.isfinite(dataset.features).all(), "NaN/Inf muessen vor dem Env ersetzt sein"


def test_warmup_marked_invalid(dataset, cfg):
    warm = cfg.resolved.features.warmup_bars
    assert not dataset.valid[:warm].any()
    assert dataset.valid[warm:].any()


def test_build_dataset_does_not_fit_scaler(synthetic_h1, cfg):
    """build_dataset wendet den Scaler nur an - ein anderer Fit ergibt andere Werte."""
    feats = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    early = build_dataset(synthetic_h1, cfg, FeatureScaler.fit(feats.iloc[:400]))
    late = build_dataset(synthetic_h1, cfg, FeatureScaler.fit(feats.iloc[400:900]))
    assert not np.allclose(early.features, late.features), (
        "Verschiedene Scaler muessen verschiedene skalierte Features ergeben; "
        "sonst wird der uebergebene Scaler ignoriert."
    )


def test_slice_reindexes_segments(dataset):
    sub = dataset.slice(200, 600)
    assert sub.n_bars == 400
    for seg in sub.segments:
        assert 0 <= seg.start < seg.end <= sub.n_bars
    np.testing.assert_allclose(sub.close, dataset.close[200:600])
    assert sub.index[0] == dataset.index[200]


def test_slice_rejects_invalid_range(dataset):
    with pytest.raises(ValueError, match="Ungueltiger Bereich"):
        dataset.slice(100, 50)
    with pytest.raises(ValueError, match="Ungueltiger Bereich"):
        dataset.slice(0, dataset.n_bars + 1)


def test_tradable_segments_skip_warmup(dataset, cfg):
    warm = cfg.resolved.features.warmup_bars
    segs = dataset.tradable_segments(min_bars=10)
    assert segs
    assert segs[0].start >= warm


def test_tradable_segments_split_on_invalid_bars(dataset):
    """Unbrauchbare Bars in der Mitte zerlegen das Segment."""
    ds = dataset
    valid = ds.valid.copy()
    valid[500:510] = False
    broken = type(ds)(
        features=ds.features, open_=ds.open_, high=ds.high, low=ds.low, close=ds.close,
        atr=ds.atr, rollovers=ds.rollovers, valid=valid, index=ds.index,
        segments=ds.segments, feature_names=ds.feature_names,
        timeframe=ds.timeframe, symbol=ds.symbol,
    )
    segs = broken.tradable_segments(min_bars=20)
    assert len(segs) >= 2
    for seg in segs:
        assert valid[seg.start:seg.end].all()


def test_tradable_segments_respect_min_length(dataset):
    assert dataset.tradable_segments(min_bars=10_000) == ()


# -------------------------------------------------------------- Benchmarks
def test_zero_cost_profile_removes_all_costs():
    zero = zero_cost_profile(CostProfile.load("tickmill"))
    assert zero.spread.typical_usd == 0.0
    assert zero.commission.mode == "none"
    assert zero.slippage.mode == "none"
    assert zero.swap.mode == "none"
    assert zero.contract_size == 1.0, "Contract Size muss erhalten bleiben"
    assert zero.min_lot == 0.01


def test_buy_and_hold_with_costs_is_worse(dataset, cfg):
    free = buy_and_hold(dataset, cfg, with_costs=False)
    paid = buy_and_hold(dataset, cfg, with_costs=True)
    assert paid.net_return < free.net_return
    assert paid.total_costs > 0.0
    assert free.total_costs == pytest.approx(0.0)


def test_buy_and_hold_makes_exactly_one_trade(dataset, cfg):
    bh = buy_and_hold(dataset, cfg, with_costs=True)
    assert bh.n_trades == 1
    assert bh.exposure > 0.95, "Buy-and-Hold muss praktisch durchgehend investiert sein"


def test_benchmark_overrides_disable_risk_limits(cfg):
    bench = cfg.with_overrides(BENCHMARK_OVERRIDES)
    assert bench.resolved.env.max_holding > cfg.resolved.env.max_holding
    assert bench.env.limits.max_drawdown_stop > 0.99
    assert bench.env.limits.force_flat_before_weekend is False


def test_buy_and_hold_not_cut_by_holding_limit(dataset, cfg):
    """Ein Buy-and-Hold, das nach 14 Tagen flach geht, ist kein Buy-and-Hold."""
    short_limit = cfg.with_overrides({"env": {"limits": {"max_holding": "1d"}}})
    bh = buy_and_hold(dataset, short_limit, with_costs=True)
    assert bh.n_trades == 1


def test_random_policy_spread_is_reported(dataset, cfg):
    res = random_policy(dataset, cfg, seeds=5)
    assert len(res.metrics) == 5
    assert res.std("net_return") >= 0.0
    assert res.quantile("sharpe", 0.95) >= res.quantile("sharpe", 0.05)
    assert "Random-Policy" in res.summary_line()


def test_random_policy_is_deterministic_per_seed(dataset, cfg):
    a = random_policy(dataset, cfg, seeds=3)
    b = random_policy(dataset, cfg, seeds=3)
    for ma, mb in zip(a.metrics, b.metrics):
        assert ma.net_return == pytest.approx(mb.net_return)
        assert ma.n_trades == mb.n_trades


def test_random_policy_percentile_of(dataset, cfg):
    res = random_policy(dataset, cfg, seeds=5)
    assert res.percentile_of("sharpe", -1e9) == 0.0
    assert res.percentile_of("sharpe", 1e9) == 1.0


def test_price_return_matches_first_open_last_close(dataset):
    expected = dataset.close[-1] / dataset.open_[0] - 1.0
    assert price_return(dataset) == pytest.approx(expected)


def test_merge_records_builds_continuous_equity():
    from rlmt5.env import EpisodeRecord
    a = EpisodeRecord(start_index=0, end_index=3)
    a.pnl_net = [10.0, -5.0]
    a.positions = [0.1, 0.0]
    a.costs = 1.0
    b = EpisodeRecord(start_index=5, end_index=7)
    b.pnl_net = [20.0]
    b.positions = [0.1]
    b.costs = 0.5
    merged = merge_records([a, b], 1_000.0)
    assert merged.equity == pytest.approx([1_000.0, 1_010.0, 1_005.0, 1_025.0])
    assert merged.costs == pytest.approx(1.5)
    assert len(merged.positions) == 3


# ---------------------------------------------------------------------------
# Dauerhaft short / flat / long
# ---------------------------------------------------------------------------

def test_constant_long_entspricht_buy_and_hold(dataset, cfg):
    """action=2 muss dasselbe liefern wie buy_and_hold -- sonst messen die
    beiden Benchmarks verschiedene Dinge und sind nicht vergleichbar."""
    a = constant_policy(dataset, cfg, 2, with_costs=True)
    b = buy_and_hold(dataset, cfg, with_costs=True)
    assert a.net_return == pytest.approx(b.net_return, rel=1e-12)
    assert a.n_trades == b.n_trades


def test_constant_flat_handelt_nicht_und_verliert_nichts(dataset, cfg):
    m = constant_policy(dataset, cfg, 1, with_costs=True)
    assert m.n_trades == 0
    assert m.total_costs == pytest.approx(0.0)
    assert m.net_return == pytest.approx(0.0)
    assert m.max_drawdown == pytest.approx(0.0)


def test_constant_short_ist_das_gegenstueck_zu_long(dataset, cfg):
    """Ohne Kosten muessen sich die Preisanteile gegenlaeufig verhalten.

    Nicht exakt spiegelbildlich: die Rendite bezieht sich auf das Eigenkapital,
    und die Pfade unterscheiden sich. Das Vorzeichen muss aber kippen.
    """
    lang = constant_policy(dataset, cfg, 2, with_costs=False)
    kurz = constant_policy(dataset, cfg, 0, with_costs=False)
    assert np.sign(lang.net_return) == -np.sign(kurz.net_return), (
        f"long {lang.net_return:+.4f}, short {kurz.net_return:+.4f}"
    )


def test_constant_policy_lehnt_unbekannte_aktion_ab(dataset, cfg):
    with pytest.raises(ValueError, match="action"):
        constant_policy(dataset, cfg, 3)


def test_signal_policy_konstant_long_ist_buy_and_hold(dataset, cfg):
    """Eine konstante Folge muss dasselbe liefern wie constant_policy."""
    from rlmt5.benchmarks import signal_policy
    import numpy as np
    a = np.full(dataset.n_bars, 2, dtype=np.int64)
    m = signal_policy(dataset, cfg, a)
    bh = buy_and_hold(dataset, cfg, with_costs=True)
    assert m.net_return == pytest.approx(bh.net_return, rel=1e-9)
    assert m.n_trades == bh.n_trades


def test_signal_policy_konstant_flat_handelt_nicht(dataset, cfg):
    from rlmt5.benchmarks import signal_policy
    import numpy as np
    m = signal_policy(dataset, cfg, np.ones(dataset.n_bars, dtype=np.int64))
    assert m.n_trades == 0
    assert m.net_return == pytest.approx(0.0, abs=1e-12)
    assert m.total_costs == pytest.approx(0.0, abs=1e-12)


def test_signal_policy_folgt_der_vorgabe(dataset, cfg):
    """Long/Flat-Wechsel muss sich in der Zahl der Trades zeigen."""
    from rlmt5.benchmarks import signal_policy
    import numpy as np
    a = np.ones(dataset.n_bars, dtype=np.int64)
    a[::200] = 2                      # vereinzelte Long-Bars
    wechsel = int((np.diff(a) != 0).sum())
    m = signal_policy(dataset, cfg, a)
    assert m.n_trades > 0, "keine Trades trotz Wechseln"
    assert m.n_trades <= wechsel + 1, (
        f"{m.n_trades} Trades bei hoechstens {wechsel + 1} Wechseln")


def test_signal_policy_ohne_kosten_ist_besser(dataset, cfg):
    from rlmt5.benchmarks import signal_policy
    import numpy as np
    rng = np.random.default_rng(5)
    a = rng.choice([1, 2], size=dataset.n_bars).astype(np.int64)
    mit = signal_policy(dataset, cfg, a, with_costs=True)
    ohne = signal_policy(dataset, cfg, a, with_costs=False)
    assert ohne.net_return > mit.net_return
    assert mit.total_costs > 0.0
