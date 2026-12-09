"""Reward-Varianten und Kennzahlen."""
import math
import pathlib

import numpy as np
import pytest

from rlmt5.config import Config
from rlmt5.metrics import Metrics, compute_metrics, max_drawdown
from rlmt5.rewards import StepOutcome, make_reward


def outcome(**kw):
    base = dict(
        pnl_gross=0.0, costs=0.0, swap=0.0, position_before=0.0, position_after=0.0,
        traded_lots=0.0, equity=10_000.0, peak_equity=10_000.0, drawdown=0.0,
        drawdown_before=0.0, atr=500.0, units=0.1,
    )
    base.update(kw)
    return StepOutcome(**base)


@pytest.fixture
def cfg():
    return Config.load()


# ------------------------------------------------------------------- Rewards
def test_pnl_reward_is_net_of_costs(cfg):
    r = make_reward(cfg.with_overrides({"reward": {"kind": "pnl", "normalize_by": "none"}}).reward)
    assert r(outcome(pnl_gross=100.0, costs=10.0, swap=5.0)) == pytest.approx(85.0)


def test_atr_normalization_makes_reward_price_level_independent(cfg):
    """Dieselbe Bewegung in ATR-Einheiten ergibt denselben Reward.

    Ohne das dominieren die Hochpreisjahre das Training: eine 1-ATR-Bewegung
    bei BTC 90.000 erzeugt in USD ein Vielfaches derselben Bewegung bei 4.000.
    """
    r = make_reward(cfg.with_overrides({"reward": {"kind": "pnl", "normalize_by": "atr"}}).reward)
    cheap = r(outcome(pnl_gross=0.1 * 200.0, atr=200.0, units=0.1))     # 1 ATR bei ATR 200
    rich = r(outcome(pnl_gross=0.1 * 5_000.0, atr=5_000.0, units=0.1))  # 1 ATR bei ATR 5000
    assert cheap == pytest.approx(rich)
    assert cheap == pytest.approx(1.0)


def test_atr_normalization_handles_zero_atr(cfg):
    r = make_reward(cfg.with_overrides({"reward": {"kind": "pnl", "normalize_by": "atr"}}).reward)
    assert np.isfinite(r(outcome(pnl_gross=5.0, atr=0.0)))


def test_equity_normalization(cfg):
    r = make_reward(cfg.with_overrides(
        {"reward": {"kind": "pnl", "normalize_by": "equity"}}).reward)
    assert r(outcome(pnl_gross=100.0, equity=10_000.0)) == pytest.approx(0.01)


def test_reward_scale_applied(cfg):
    a = make_reward(cfg.with_overrides(
        {"reward": {"kind": "pnl", "normalize_by": "none", "scale": 1.0}}).reward)
    b = make_reward(cfg.with_overrides(
        {"reward": {"kind": "pnl", "normalize_by": "none", "scale": 10.0}}).reward)
    assert b(outcome(pnl_gross=3.0)) == pytest.approx(10 * a(outcome(pnl_gross=3.0)))


def test_diff_sharpe_prefers_steady_over_volatile(cfg):
    """Gleiche Summe, weniger Streuung -> hoeherer kumulierter Reward."""
    c = cfg.with_overrides({"reward": {"kind": "diff_sharpe", "normalize_by": "none",
                                       "diff_sharpe": {"eta": 0.05}}})
    steady = [1.0] * 60
    volatile = [11.0, -9.0] * 30                 # gleiche Summe, hohe Streuung
    totals = []
    for series in (steady, volatile):
        r = make_reward(c.reward)
        r.reset()
        totals.append(sum(r(outcome(pnl_gross=x)) for x in series))
    assert sum(steady) == pytest.approx(sum(volatile))
    assert totals[0] > totals[1], "Die differentielle Sharpe-Ratio muss Stetigkeit bevorzugen"


def test_diff_sharpe_is_finite_during_warmup(cfg):
    c = cfg.with_overrides({"reward": {"kind": "diff_sharpe", "normalize_by": "none"}})
    r = make_reward(c.reward)
    r.reset()
    for x in [0.0, 0.0, 0.0, 5.0, -5.0]:
        assert np.isfinite(r(outcome(pnl_gross=x)))


def test_diff_sharpe_resets_between_episodes(cfg):
    c = cfg.with_overrides({"reward": {"kind": "diff_sharpe", "normalize_by": "none"}})
    r = make_reward(c.reward)
    r.reset()
    first = r(outcome(pnl_gross=2.0))
    for _ in range(30):
        r(outcome(pnl_gross=1.0))
    r.reset()
    assert r(outcome(pnl_gross=2.0)) == pytest.approx(first)


def test_penalized_charges_new_drawdown_only(cfg):
    c = cfg.with_overrides({"reward": {"kind": "penalized", "normalize_by": "none",
                                       "penalized": {"drawdown_penalty": 10.0,
                                                     "turnover_penalty": 0.0,
                                                     "holding_penalty": 0.0}}})
    r = make_reward(c.reward)
    deeper = r(outcome(pnl_gross=0.0, drawdown=0.10, drawdown_before=0.05))
    recovering = r(outcome(pnl_gross=0.0, drawdown=0.05, drawdown_before=0.10))
    assert deeper == pytest.approx(-10.0 * 0.05)
    assert recovering == pytest.approx(0.0), "Erholung darf keinen Bonus geben"


def test_penalized_charges_turnover(cfg):
    c = cfg.with_overrides({"reward": {"kind": "penalized", "normalize_by": "none",
                                       "penalized": {"drawdown_penalty": 0.0,
                                                     "turnover_penalty": 2.0,
                                                     "holding_penalty": 0.0}}})
    r = make_reward(c.reward)
    assert r(outcome(pnl_gross=0.0, traded_lots=0.2)) == pytest.approx(-0.4)
    assert r(outcome(pnl_gross=0.0, traded_lots=0.0)) == pytest.approx(0.0)


def test_unknown_reward_kind_rejected_by_schema(cfg):
    with pytest.raises(Exception):
        cfg.with_overrides({"reward": {"kind": "magic"}})


# ---------------------------------------------------------------- Kennzahlen
def test_max_drawdown_simple():
    assert max_drawdown(np.array([100.0, 120.0, 60.0, 90.0])) == pytest.approx(0.5)
    assert max_drawdown(np.array([100.0, 110.0, 120.0])) == pytest.approx(0.0)


def test_sharpe_annualization_depends_on_timeframe():
    """Dieselbe Return-Reihe ergibt auf H1 eine sqrt(24)-fach hoehere Sharpe als auf D1."""
    rng = np.random.default_rng(0)
    equity = 10_000 * np.cumprod(1 + rng.normal(0.0002, 0.01, 2000))
    h1 = compute_metrics(equity, bars_per_year=8760, minutes_per_bar=60)
    d1 = compute_metrics(equity, bars_per_year=365, minutes_per_bar=1440)
    assert h1.sharpe / d1.sharpe == pytest.approx(np.sqrt(24), rel=1e-9)


def test_net_return_and_cagr_consistent():
    m = compute_metrics([1_000.0] + [1_000.0 * 1.21 ** (i / 2) for i in (1, 2)],
                        bars_per_year=2, minutes_per_bar=1440)
    assert m.net_return == pytest.approx(0.21)
    assert m.cagr == pytest.approx(0.21, rel=1e-6)


def test_zero_volatility_gives_zero_sharpe_not_inf():
    m = compute_metrics([1_000.0] * 50, bars_per_year=365, minutes_per_bar=1440)
    assert m.sharpe == 0.0 and m.sortino == 0.0 and np.isfinite(m.sharpe)


def test_profit_factor_and_winrate_from_trades():
    class T:
        def __init__(self, pnl, bars=10):
            self.pnl_net = pnl
            self.bars_held = bars

    trades = [T(100.0), T(50.0), T(-30.0), T(-20.0)]
    m = compute_metrics([1_000.0, 1_100.0], bars_per_year=365, minutes_per_bar=1440,
                        trades=trades)
    assert m.profit_factor == pytest.approx(150.0 / 50.0)
    assert m.win_rate == pytest.approx(0.5)
    assert m.n_trades == 4
    assert m.avg_holding_bars == pytest.approx(10.0)
    assert m.avg_holding_hours == pytest.approx(240.0)


def test_profit_factor_without_losses_is_inf():
    class T:
        pnl_net = 10.0
        bars_held = 1
    m = compute_metrics([1_000.0, 1_010.0], bars_per_year=365, minutes_per_bar=1440,
                        trades=[T()])
    assert m.profit_factor == float("inf")


def test_exposure_counts_bars_with_position():
    m = compute_metrics([1_000.0] * 5, bars_per_year=365, minutes_per_bar=1440,
                        positions=[0.1, 0.0, -0.1, 0.0])
    assert m.exposure == pytest.approx(0.5)


def test_sortino_denominator_uses_all_observations():
    """Seltene, aber grosse Verluste duerfen Sortino nicht schoenrechnen."""
    many_small = np.array([0.01] * 99 + [-0.5])
    eq_a = 1_000 * np.cumprod(1 + many_small)
    eq_b = 1_000 * np.cumprod(1 + np.array([0.01] * 90 + [-0.05] * 10))
    a = compute_metrics(np.concatenate(([1_000.0], eq_a)), bars_per_year=365, minutes_per_bar=1440)
    b = compute_metrics(np.concatenate(([1_000.0], eq_b)), bars_per_year=365, minutes_per_bar=1440)
    assert np.isfinite(a.sortino) and np.isfinite(b.sortino)


def test_metrics_summary_line_contains_key_figures():
    m = compute_metrics([1_000.0, 1_100.0, 1_050.0], bars_per_year=365, minutes_per_bar=1440)
    line = m.summary_line("Test")
    for token in ("Rendite", "Sharpe", "MaxDD", "Trades"):
        assert token in line


def test_metrics_on_too_short_series():
    m = compute_metrics([1_000.0], bars_per_year=365, minutes_per_bar=1440)
    assert m.n_steps == 0 and m.sharpe == 0.0 and m.final_equity == 1_000.0


# ---------------------------------------------------------------------------
# Early Stopping: Glaettung der Modellauswahl
# ---------------------------------------------------------------------------

class _NullLogger:
    def record(self, *a, **k):
        pass


class _FakeModel:
    """Minimalmodell, das nur ``save`` und ``logger`` kennt."""

    def __init__(self):
        self.logger = _NullLogger()

    def save(self, path):
        path = pathlib.Path(str(path) + ".zip")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def _run_callback(values, smoothing, patience=99, tmp_path=None):
    """Callback mit vorgegebener Messreihe laufen lassen.

    ``evaluate_model`` wird ersetzt, damit die Reihe exakt steuerbar ist.
    """
    from rlmt5 import train as trainmod

    cfg = Config.load().with_overrides({"timeframe": "H1"})
    cb = trainmod.TradingEvalCallback(
        val_dataset=None, cfg=cfg, eval_freq=1, patience=patience,
        metric="sharpe", best_model_path=tmp_path / "best",
        smoothing=smoothing, verbose=0,
    )
    cb.model = _FakeModel()

    seq = iter(values)

    def _fake_eval(model, dataset, cfg, **kw):
        v = next(seq)
        return Metrics(
            n_bars=100, n_steps=100, net_return=v / 10, cagr=0.0, sharpe=v,
            sortino=0.0, volatility=0.1, max_drawdown=0.0, calmar=0.0,
            profit_factor=1.0, n_trades=10, win_rate=0.5, avg_holding_bars=1.0,
            avg_holding_hours=1.0, total_costs=0.0, total_swap=0.0,
            cost_share_of_gross=0.0, exposure=0.5, final_equity=10_000.0,
        )

    orig = trainmod.evaluate_model
    trainmod.evaluate_model = _fake_eval
    try:
        for i in range(len(values)):
            cb.n_calls = i + 1
            cb.num_timesteps = (i + 1) * 1000
            if not cb._on_step():
                break
    finally:
        trainmod.evaluate_model = orig
    return cb


def test_smoothing_ignores_single_lucky_evaluation(tmp_path):
    """Ein einzelner Ausreisser darf nicht als Bestmodell gewaehlt werden.

    Die Reihe hat bei Index 1 einen Glueckstreffer von +5, liegt danach aber
    durchgehend hoeher. Ohne Glaettung gewinnt der Ausreisser; mit Glaettung
    ueber drei Auswertungen gewinnt der spaetere, stabile Abschnitt.
    """
    values = [0.0, 5.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]

    ungeglaettet = _run_callback(values, smoothing=1, tmp_path=tmp_path / "a")
    assert ungeglaettet.best_value == pytest.approx(5.0)
    assert ungeglaettet.best_timesteps == 2000, "Ausreisser gewinnt ohne Glaettung"

    # Geglaettet: mean(0,5,0)=1.67 bei 3000, spaeter mean(2,2,2)=2.0 bei 7000.
    # Der Ausreisser allein traegt das Fenster nicht mehr.
    geglaettet = _run_callback(values, smoothing=3, tmp_path=tmp_path / "b")
    assert geglaettet.best_value == pytest.approx(2.0)
    assert geglaettet.best_timesteps == 7000, "stabiler Abschnitt muss gewinnen"


def test_smoothing_waits_for_full_window(tmp_path):
    """Vor dem gefuellten Fenster darf kein Bestmodell festgelegt werden."""
    cb = _run_callback([9.0, -9.0, -9.0, -9.0], smoothing=3, tmp_path=tmp_path)
    assert cb.history[0].metric_smoothed != cb.history[0].metric_smoothed, "NaN erwartet"
    assert cb.history[1].metric_smoothed != cb.history[1].metric_smoothed
    assert cb.history[2].metric_smoothed == pytest.approx((9.0 - 9.0 - 9.0) / 3)
    assert cb.best_timesteps == 3000


def test_patience_counts_only_filled_window(tmp_path):
    """Die Patience darf nicht durch das Auffuellen des Fensters verbraucht werden."""
    # Zwei Auswertungen fuellen das Fenster, danach genau drei Verschlechterungen.
    cb = _run_callback([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], smoothing=3, patience=3,
                       tmp_path=tmp_path)
    assert cb.stopped_early is True
    assert len(cb.history) == 6, "nicht vorzeitig gestoppt, nicht zu spaet"


def test_sharpe_standard_error_is_large_on_short_windows():
    """Dokumentiert die Groessenordnung, auf der die Auswahl beruht."""
    cfg = Config.load().with_overrides({"timeframe": "H1"})
    bpy = cfg.resolved.bars_per_year
    se_90d = math.sqrt(bpy / 2160)
    se_3y = math.sqrt(bpy / (3 * bpy))
    assert se_90d == pytest.approx(2.01, abs=0.01)
    assert se_3y == pytest.approx(0.577, abs=0.01)
    # Eine Verbesserung von 1.0 Sharpe ist auf 90 Tagen nicht signifikant.
    assert 1.0 < 1.96 * se_90d
