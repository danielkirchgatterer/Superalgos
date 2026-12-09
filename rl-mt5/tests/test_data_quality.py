"""Resampling-Konvention und Datenintegritaetspruefung."""
import numpy as np
import pandas as pd
import pytest

from rlmt5.data import OHLCV, resample_ohlcv
from rlmt5.data_quality import check_and_segment, compare_sources
from rlmt5.timeframe import TimeframeRegistry


@pytest.fixture(scope="module")
def registry():
    return TimeframeRegistry.load()


def test_resample_timestamp_is_interval_start(synthetic_m1, registry):
    tf = registry.get("H1")
    out, _ = resample_ohlcv(synthetic_m1, tf)
    first = out.index[0]
    assert first == pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    # Open der H1-Bar == Open der Minute 00:00, Close == Close der Minute 00:59
    assert out["open"].iloc[0] == pytest.approx(synthetic_m1["open"].iloc[0])
    assert out["close"].iloc[0] == pytest.approx(synthetic_m1["close"].iloc[59])
    assert out["high"].iloc[0] == pytest.approx(synthetic_m1["high"].iloc[:60].max())
    assert out["low"].iloc[0] == pytest.approx(synthetic_m1["low"].iloc[:60].min())
    assert out["volume"].iloc[0] == pytest.approx(synthetic_m1["volume"].iloc[:60].sum())


def test_resample_bar_count_matches_timeframe(synthetic_m1, registry):
    for name, divisor in [("M5", 5), ("M15", 15), ("H1", 60), ("H4", 240), ("D1", 1440)]:
        out, _ = resample_ohlcv(synthetic_m1, registry.get(name))
        assert len(out) == len(synthetic_m1) // divisor, name


def test_resample_drops_incomplete_aggregates(synthetic_m1, registry):
    """Eine H1-Bar aus nur 10 Minuten darf nicht als vollwertige Bar erscheinen."""
    partial = pd.concat([synthetic_m1.iloc[:60], synthetic_m1.iloc[120:130]])
    out, report = resample_ohlcv(partial, registry.get("H1"))
    assert report.incomplete_bars == 1
    assert len(out) == 1


def test_resample_is_causal_within_bars(synthetic_m1, registry):
    """Minuten einer spaeteren Stunde duerfen frueher Bars nicht beeinflussen."""
    tf = registry.get("H1")
    a, _ = resample_ohlcv(synthetic_m1, tf)
    tampered = synthetic_m1.copy()
    tampered.iloc[600:] *= 3.0
    b, _ = resample_ohlcv(tampered, tf)
    k = 600 // 60
    pd.testing.assert_frame_equal(a.iloc[:k], b.iloc[:k])


def test_gaps_create_segments(synthetic_m1, registry):
    tf = registry.get("H1")
    h1, _ = resample_ohlcv(synthetic_m1, tf)
    with_gap = pd.concat([h1.iloc[:300], h1.iloc[320:]])     # 20 Bars fehlen
    clean, report = check_and_segment(
        with_gap, tf, symbol="T", source="test", max_gap_bars=3, min_segment_bars=0,
    )
    assert report.gaps == 1
    assert report.largest_gap_bars == 20
    assert len(report.segments) == 2
    assert report.segments[0].length == 300
    assert report.usable_bars == len(clean)


def test_small_gaps_do_not_split_segments(synthetic_m1, registry):
    tf = registry.get("H1")
    h1, _ = resample_ohlcv(synthetic_m1, tf)
    with_gap = pd.concat([h1.iloc[:300], h1.iloc[302:]])     # 2 Bars fehlen
    _, report = check_and_segment(with_gap, tf, symbol="T", source="test", max_gap_bars=3)
    assert report.gaps == 0 and len(report.segments) == 1


def test_short_segments_are_discarded(synthetic_m1, registry):
    tf = registry.get("H1")
    h1, _ = resample_ohlcv(synthetic_m1, tf)
    with_gap = pd.concat([h1.iloc[:50], h1.iloc[200:]])
    _, report = check_and_segment(
        with_gap, tf, symbol="T", source="test", max_gap_bars=3, min_segment_bars=100,
    )
    assert len(report.segments) == 1 and report.segments[0].length > 100


def test_ohlc_violations_removed(synthetic_h1, registry):
    bad = synthetic_h1.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = bad["low"].iloc[10] - 1.0   # high < low
    bad.iloc[20, bad.columns.get_loc("close")] = bad["high"].iloc[20] + 5.0  # close > high
    clean, report = check_and_segment(bad, registry.get("H1"), symbol="T", source="test")
    assert report.ohlc_violations == 2
    assert len(clean) == len(bad) - 2


def test_ohlc_violations_can_fail_hard(synthetic_h1, registry):
    bad = synthetic_h1.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = bad["low"].iloc[10] - 1.0
    with pytest.raises(ValueError, match="OHLC-Verletzungen"):
        check_and_segment(bad, registry.get("H1"), symbol="T", source="test",
                          fail_on_ohlc_violation=True)


def test_duplicates_removed(synthetic_h1, registry):
    dup = pd.concat([synthetic_h1, synthetic_h1.iloc[100:110]]).sort_index()
    clean, report = check_and_segment(dup, registry.get("H1"), symbol="T", source="test")
    assert report.duplicates_removed == 10
    assert clean.index.is_unique


def test_nonpositive_prices_removed(synthetic_h1, registry):
    bad = synthetic_h1.copy()
    bad.iloc[5, bad.columns.get_loc("low")] = 0.0
    bad.iloc[6, bad.columns.get_loc("close")] = -1.0
    clean, report = check_and_segment(bad, registry.get("H1"), symbol="T", source="test")
    assert report.nonpositive_prices == 2
    assert (clean[["open", "high", "low", "close"]] > 0).all().all()


def test_outliers_are_flagged_not_removed(synthetic_h1, registry):
    bad = synthetic_h1.copy()
    spike = bad["close"].iloc[200] * 1.5                     # OHLC-konsistenter Flash-Move
    bad.iloc[200, bad.columns.get_loc("close")] = spike
    bad.iloc[200, bad.columns.get_loc("high")] = spike
    clean, report = check_and_segment(bad, registry.get("H1"), symbol="T", source="test",
                                      max_abs_return_atr=5.0, atr_period=14)
    assert report.outlier_returns >= 1
    assert len(clean) == len(bad), "Ausreisser sind Marktrealitaet und duerfen nicht entfernt werden"
    assert clean["is_outlier"].sum() >= 1


def test_coverage_reported(synthetic_h1, registry):
    _, report = check_and_segment(synthetic_h1, registry.get("H1"), symbol="T", source="test")
    assert report.coverage == pytest.approx(1.0)
    assert report.bars == report.expected_bars


def test_compare_sources_detects_mismatch(synthetic_h1):
    other = synthetic_h1.copy()
    other["close"] *= 1.05
    res = compare_sources(synthetic_h1, other, max_median_rel_dev=0.005)
    assert res["passed"] is False
    assert res["median_rel_dev"] == pytest.approx(0.05 / 1.05, rel=1e-3)
    same = compare_sources(synthetic_h1, synthetic_h1, max_median_rel_dev=0.005)
    assert same["passed"] is True and same["median_rel_dev"] == pytest.approx(0.0)


def test_report_json_roundtrip(tmp_path, synthetic_h1, registry):
    import json
    _, report = check_and_segment(synthetic_h1, registry.get("H1"), symbol="T", source="test")
    p = report.to_json(tmp_path / "q.json")
    data = json.loads(p.read_text())
    assert data["timeframe"] == "H1" and data["usable_bars"] == report.usable_bars
    assert "Bars" in report.summary()
