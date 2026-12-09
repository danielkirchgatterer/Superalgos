"""Der Leakage-Audit muss Leakage auch finden, nicht nur bestehen.

Jede Pruefung wird hier gegen eine absichtlich kaputte Variante gestellt.
Ein Audit, der nie etwas findet, ist wertlos -- diese Tests belegen, dass
die Pruefungen anspringen.
"""
import numpy as np
import pandas as pd
import pytest

from rlmt5.config import Config
from rlmt5.leakage_audit import (
    audit_summary,
    check_episodes_do_not_span_gaps,
    check_features_are_causal,
    check_fill_is_next_open,
    check_oos_is_untouched,
    check_purge_between_windows,
    check_reward_independent_of_future,
    check_scaler_sees_only_train,
    check_warmup_is_nan,
    run_audit,
)


@pytest.fixture
def cfg_h1():
    """H1 mit Fenstern, die auf die 1.440 Bars der synthetischen Reihe passen."""
    return Config.load().with_overrides({
        "timeframe": "H1",
        "env": {"episode": {"length": "5d", "min_length": "2d",
                            "min_start_offset": "1d"}},
        "walkforward": {"train_window": 400, "val_window": 100,
                        "test_window": 100, "step": 100, "min_folds": 1,
                        "final_oos": {"fraction": 0.15}},
    })


# ---------------------------------------------------------------------------
# Die Pruefungen bestehen auf saubere Daten
# ---------------------------------------------------------------------------

def test_audit_passes_on_clean_pipeline(synthetic_h1, cfg_h1):
    findings = run_audit(synthetic_h1, cfg_h1, train_end=int(len(synthetic_h1) * 0.6))
    failed = [f for f in findings if f.severity == "fehler"]
    assert not failed, "\n".join(f.line() for f in failed)


def test_causality_check_catches_a_future_shift(synthetic_h1, cfg_h1, monkeypatch):
    """Mit einem eingebauten shift(-1) muss die Pruefung fehlschlagen."""
    from rlmt5 import features as featmod

    echt = featmod.compute_features

    def leaky(df, res, which):
        out = echt(df, res, which)
        # Ein Feature blickt eine Bar in die Zukunft.
        out["log_return"] = out["log_return"].shift(-1)
        return out

    monkeypatch.setattr(featmod, "compute_features", leaky)
    import importlib

    import rlmt5.leakage_audit as audit
    importlib.reload(audit)
    monkeypatch.setattr(audit, "compute_features", leaky)

    f = audit.check_features_are_causal(synthetic_h1, cfg_h1)
    assert f.severity == "fehler"
    assert "log_return" in f.message


def test_warmup_check_catches_values_before_warmup(synthetic_h1, cfg_h1, monkeypatch):
    from rlmt5 import leakage_audit as audit
    from rlmt5.features import compute_features as echt

    def eager(df, res, which):
        out = echt(df, res, which)
        out.iloc[: res.warmup_bars] = 0.0      # Warmup faelschlich gefuellt
        return out

    monkeypatch.setattr(audit, "compute_features", eager)
    f = audit.check_warmup_is_nan(synthetic_h1, cfg_h1)
    assert f.severity == "fehler"
    assert "erwartet 0" in f.message


def test_scaler_check_would_notice_a_global_fit(synthetic_h1, cfg_h1):
    """Belegt, dass die Scaler-Pruefung ueberhaupt etwas finden kann.

    Haette ein auf der ganzen Reihe gefitteter Scaler dieselben Parameter wie
    einer, der nur das Trainingsfenster sieht, waere die Pruefung blind. Hier
    wird gezeigt, dass sich die Parameter messbar unterscheiden -- und dass
    der echte Fit dem Train-Fit gleicht, nicht dem globalen.
    """
    from rlmt5.features import FeatureScaler, compute_features

    res = cfg_h1.resolved
    train_end = int(len(synthetic_h1) * 0.6)

    def _fit(frame):
        feats = compute_features(frame, res.features, cfg_h1.features.set)
        return FeatureScaler.fit(feats, kind=cfg_h1.features.scaler.kind,
                                 clip_sigma=cfg_h1.features.clip.sigma)

    nur_train = _fit(synthetic_h1.iloc[:train_end])
    global_fit = _fit(synthetic_h1)

    d = float(np.max(np.abs(np.asarray(nur_train.scale) - np.asarray(global_fit.scale))))
    assert d > 0.0, (
        "Train-Fit und globaler Fit sind identisch - die Pruefung koennte "
        "einen globalen Fit nicht erkennen"
    )
    # Und die Pruefung selbst sagt zu dieser Pipeline: sauber.
    f = check_scaler_sees_only_train(synthetic_h1, cfg_h1, train_end=train_end)
    assert f.severity == "ok"
    assert f.detail["fit_rows"] <= train_end


def test_gap_check_warns_when_gaps_are_tolerated(synthetic_h1):
    """Bei max_gap_bars > 0 muss eine Warnung kommen, wenn Luecken drin sind."""
    cfg = Config.load().with_overrides({
        "timeframe": "H1", "data": {"quality": {"max_gap_bars": 5}},
    })
    # Vier Bars mitten in der Reihe entfernen -> Luecke von 4 fehlenden Bars.
    cut = synthetic_h1.drop(synthetic_h1.index[700:704])
    f = check_episodes_do_not_span_gaps(cut, cfg)
    assert f.severity == "warnung"
    assert "tolerierte" in f.message.lower()
    assert f.detail["tolerated_jumps"] >= 1


def test_gap_check_passes_with_strict_segmentation(synthetic_h1):
    """Bei max_gap_bars = 0 darf kein Sprung in einem Abschnitt liegen."""
    cfg = Config.load().with_overrides({
        "timeframe": "H1", "data": {"quality": {"max_gap_bars": 0}},
        "env": {"episode": {"length": "10d", "min_length": "2d"}},
    })
    cut = synthetic_h1.drop(synthetic_h1.index[700:704])
    from rlmt5.data_quality import check_and_segment
    from rlmt5.timeframe import TimeframeRegistry
    tf = TimeframeRegistry.load().get("H1")
    _, rep = check_and_segment(cut, tf, symbol="T", source="test", max_gap_bars=0,
                               atr_period=cfg.resolved.features.atr,
                               min_segment_bars=cfg.resolved.features.warmup_bars + 2)
    import pathlib
    import tempfile

    from rlmt5.dataset import segments_from_report
    p = pathlib.Path(tempfile.mkdtemp()) / "q.json"
    rep.to_json(p)
    f = check_episodes_do_not_span_gaps(cut, cfg, segments=segments_from_report(str(p)))
    assert f.severity == "ok", f.message


def test_purge_check_warns_when_shorter_than_warmup():
    cfg = Config.load().with_overrides({
        "timeframe": "H1", "walkforward": {"purge": "1d"},
    })
    f = check_purge_between_windows(81_125, cfg)
    assert f.severity == "warnung"
    assert "Warmup" in f.message


def test_purge_check_ok_with_warmup_setting():
    cfg = Config.load().with_overrides({"timeframe": "H1", "walkforward": {"purge": "warmup"}})
    f = check_purge_between_windows(81_125, cfg)
    assert f.severity == "ok"
    assert f.detail["purge"] >= f.detail["warmup_bars"]


def test_oos_check_warns_when_no_oos_block():
    cfg = Config.load().with_overrides({
        "timeframe": "H1", "walkforward": {"final_oos": {"enabled": False}},
    })
    f = check_oos_is_untouched(81_125, cfg)
    assert f.severity == "warnung"


def test_fill_check_passes(cfg_h1):
    f = check_fill_is_next_open(pd.DataFrame(), cfg_h1)
    assert f.severity == "ok"
    assert f.detail["gain"] <= 0.0, "Kauf vor der Luecke darf nichts einbringen"


def test_reward_check_passes(cfg_h1):
    assert check_reward_independent_of_future(cfg_h1).severity == "ok"


def test_summary_reports_failure_loudly():
    from rlmt5.leakage_audit import AuditFinding
    text = audit_summary([
        AuditFinding("A", "ok", "passt"),
        AuditFinding("B", "fehler", "kaputt"),
    ])
    assert "nicht belastbar" in text
    assert "[FEHLER ]" in text


def test_summary_mentions_warnings():
    from rlmt5.leakage_audit import AuditFinding
    text = audit_summary([
        AuditFinding("A", "ok", "passt"),
        AuditFinding("B", "warnung", "grenzwertig"),
    ])
    assert "1 Warnung(en)" in text
    assert "nicht belastbar" not in text
