"""TF-Skalierung: der Timeframe muss der einzige Schalter sein."""
import pytest

from rlmt5.config import Config
from rlmt5.timeframe import TimeframeError, TimeframeRegistry, parse_duration_minutes


@pytest.fixture(scope="module")
def registry():
    return TimeframeRegistry.load()


@pytest.mark.parametrize(("text", "minutes"), [
    ("30m", 30), ("4h", 240), ("1d", 1440), ("90d", 129_600), ("2w", 20_160), ("1y", 525_600),
])
def test_parse_duration(text, minutes):
    assert parse_duration_minutes(text) == minutes


@pytest.mark.parametrize("bad", ["", "abc", "10 fortnights", "d10", "-5d"])
def test_parse_duration_rejects_garbage(bad):
    with pytest.raises(TimeframeError):
        parse_duration_minutes(bad)


def test_bars_per_year_matches_minutes(registry):
    for tf in registry:
        assert tf.bars_per_year == pytest.approx(365 * 1440 / tf.minutes)


def test_annualization_is_sqrt_of_bars_per_year(registry):
    h1, d1 = registry.get("H1"), registry.get("D1")
    assert h1.annualization_sqrt == pytest.approx(8760 ** 0.5)
    assert d1.annualization_sqrt == pytest.approx(365 ** 0.5)
    # H1 muss genau sqrt(24)-mal so stark annualisieren wie D1
    assert h1.annualization_sqrt / d1.annualization_sqrt == pytest.approx(24 ** 0.5)


def test_same_calendar_time_yields_proportional_bars(registry):
    for name, expected in [("M5", 25_920), ("M15", 8_640), ("H1", 2_160), ("H4", 540), ("D1", 90)]:
        assert registry.get(name).to_bars("90d") == expected


def test_to_bars_minimum_prevents_collapse(registry):
    assert registry.get("D1").to_bars("30m", minimum=1) == 1


def test_integer_values_are_bars_not_minutes(registry):
    assert registry.get("H4").to_bars(14) == 14
    assert registry.get("M5").to_bars(14) == 14


def test_period_mode_bars_is_timeframe_invariant(registry):
    for name in registry.names:
        assert registry.get(name).scale_period(14, mode="bars") == 14


def test_period_mode_time_scales_with_timeframe(registry):
    # 14 H1-Bars = 14 h -> M15 braucht 56 Bars, H4 braucht 4 (abgerundet 3.5 -> 4)
    assert registry.get("M15").scale_period(14, mode="time") == 56
    assert registry.get("H1").scale_period(14, mode="time") == 14
    assert registry.get("H4").scale_period(14, mode="time") == 4


def test_clamping_is_reported_not_silent(registry):
    bars, clamped = registry.get("D1").scale_period_checked(14, mode="time", minimum=2)
    assert (bars, clamped) == (2, True)
    bars, clamped = registry.get("H1").scale_period_checked(14, mode="time", minimum=2)
    assert (bars, clamped) == (14, False)


def test_unknown_timeframe_raises(registry):
    with pytest.raises(TimeframeError):
        registry.get("H3")


def test_config_resolves_all_time_fields_per_timeframe():
    base = Config.load()
    h1 = base.with_overrides({"timeframe": "H1"}).resolved
    d1 = base.with_overrides({"timeframe": "D1"}).resolved
    # Episodenlaenge 90d, Haltedauer 14d, WF-Fenster: alle proportional
    assert (h1.env.episode_length, d1.env.episode_length) == (2160, 90)
    assert (h1.env.max_holding, d1.env.max_holding) == (336, 14)
    assert (h1.walkforward.train_window, d1.walkforward.train_window) == (12_960, 540)
    assert h1.walkforward.fold_span > d1.walkforward.fold_span


def test_config_rejects_unknown_timeframe():
    with pytest.raises(Exception):
        Config.load().with_overrides({"timeframe": "H7"})


def test_time_mode_emits_warnings_when_periods_collapse():
    res = Config.load().with_overrides(
        {"timeframe": "D1", "features": {"period_mode": "time"}}
    ).resolved
    assert res.warnings, "Kollabierte Perioden muessen gemeldet werden"
    assert any("geklemmt" in w for w in res.warnings)


def test_fingerprint_changes_with_timeframe():
    base = Config.load()
    assert base.with_overrides({"timeframe": "H1"}).fingerprint() \
        != base.with_overrides({"timeframe": "H4"}).fingerprint()
