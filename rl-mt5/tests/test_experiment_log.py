"""Variantenprotokoll und Mehrfachtest-Korrektur."""
import math

import pytest

from rlmt5.config import Config
from rlmt5.experiment_log import (
    ExperimentEntry,
    ExperimentLog,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    overfitting_warning,
)


@pytest.fixture
def log(tmp_path):
    return ExperimentLog(tmp_path / "experiments.jsonl")


@pytest.fixture
def cfg():
    return Config.load()


def _entry(cfg, *, sharpe, seed, kind="train", n_obs=10_000):
    e = ExperimentEntry.from_config(cfg, kind=kind, seed=seed, n_observations=n_obs)
    e.sharpe = sharpe
    return e


def test_append_and_read(log, cfg):
    log.append(_entry(cfg, sharpe=0.5, seed=1))
    log.append(_entry(cfg, sharpe=0.7, seed=2))
    entries = log.entries()
    assert len(entries) == 2
    assert {e.seed for e in entries} == {1, 2}


def test_seeds_do_not_count_as_variants(log, cfg):
    """Mehrere Seeds derselben Konfiguration sind eine Hypothese, nicht mehrere."""
    for seed in (1, 2, 3, 4, 5):
        log.append(_entry(cfg, sharpe=0.1 * seed, seed=seed))
    counts = log.variant_counts()
    assert counts["runs"] == 5
    assert counts["distinct_configs"] == 1
    assert counts["seeds"] == 5


def test_distinct_configs_counted_per_dimension(log, cfg):
    log.append(_entry(cfg, sharpe=0.3, seed=1))
    log.append(_entry(cfg.with_overrides({"timeframe": "H4"}), sharpe=0.4, seed=1))
    log.append(_entry(cfg.with_overrides({"reward": {"kind": "penalized"}}), sharpe=0.5, seed=1))
    log.append(_entry(cfg.with_overrides({"costs": {"profile": "ftmo"}}), sharpe=0.6, seed=1))
    log.append(_entry(cfg.with_overrides(
        {"training": {"hyperparams": {"learning_rate": 0.001}}}), sharpe=0.7, seed=1))
    counts = log.variant_counts()
    assert counts["distinct_configs"] == 5
    assert counts["timeframes"] == 2
    assert counts["reward_kinds"] == 2
    assert counts["cost_profiles"] == 2
    assert counts["hyperparam_sets"] == 2


def test_best_entry(log, cfg):
    log.append(_entry(cfg, sharpe=0.2, seed=1))
    log.append(_entry(cfg, sharpe=1.1, seed=2))
    log.append(_entry(cfg, sharpe=0.6, seed=3))
    assert log.best("sharpe").sharpe == pytest.approx(1.1)


def test_empty_log_is_safe(log):
    assert log.entries() == []
    assert log.best() is None
    assert log.variant_counts()["runs"] == 0


def test_expected_max_sharpe_grows_with_trials():
    var = 0.25
    values = [expected_max_sharpe(n, var) for n in (2, 5, 20, 100, 1000)]
    assert all(b > a for a, b in zip(values[:-1], values[1:]))
    assert expected_max_sharpe(1, var) == 0.0


def test_deflated_sharpe_falls_with_more_trials():
    kw = dict(n_observations=10_000, sharpe_variance=0.01)
    values = [deflated_sharpe_ratio(0.02, n_trials=n, **kw) for n in (1, 5, 20, 100)]
    assert all(b <= a for a, b in zip(values[:-1], values[1:]))


def test_deflated_sharpe_bounded():
    for n in (1, 10, 500):
        d = deflated_sharpe_ratio(0.05, n_trials=n, n_observations=5_000,
                                  sharpe_variance=0.02)
        assert 0.0 <= d <= 1.0


def test_warning_text_mentions_counts_and_dsr(log, cfg):
    for i, seed in enumerate((1, 2)):
        log.append(_entry(cfg.with_overrides(
            {"training": {"hyperparams": {"learning_rate": 1e-5 * (i + 1)}}}),
            sharpe=0.5 + 0.3 * i, seed=seed))
    text = overfitting_warning(log, best_sharpe_annualized=0.8, bars_per_year=8760,
                               n_observations=10_000, kind="train")
    assert "Eindeutige Konfigurationen" in text
    assert "Deflationierte Sharpe-Ratio" in text
    assert "breite Parameterspanne" in text


def test_warning_flags_many_variants(log, cfg):
    """Viele Varianten und eine moderate Sharpe -> Warnung muss erscheinen."""
    for i in range(30):
        log.append(_entry(cfg.with_overrides(
            {"training": {"hyperparams": {"learning_rate": 1e-6 * (i + 1)}}}),
            sharpe=0.3 + 0.02 * i, seed=1))
    text = overfitting_warning(log, best_sharpe_annualized=0.88, bars_per_year=8760,
                               n_observations=2_000, kind="train")
    assert "WARNUNG" in text


def test_log_handles_corrupt_lines(log, cfg):
    log.append(_entry(cfg, sharpe=0.4, seed=1))
    with log.path.open("a") as fh:
        fh.write("das ist kein JSON\n")
        fh.write('{"unerwartetes_feld": 1}\n')
    assert len(log.entries()) == 1


def test_foldnummer_am_notizanfang_bildet_keine_eigene_variante(log, cfg):
    """Walk-Forward-Notizen beginnen mit "Fold N" -- ohne Leerzeichen davor.

    Ein Suchmuster " Fold " greift dort nicht, und dann zaehlt jeder Fold als
    eigene Variante. Das hat die Overfitting-Latte einmal von 23 auf 166
    Varianten aufgeblasen und damit einen Befund als "mit der Zahl der
    Versuche erklaerbar" ausgewiesen, der nie so oft geprueft wurde.
    """
    for i in range(5):
        e = _entry(cfg, sharpe=0.1 * i, seed=42, kind="walkforward")
        e.note = f"Fold {i} Test 2019-06-07..2019-09-05"
        log.append(e)
    e = log.entries()
    assert len({x.variant_key for x in e}) == 1, (
        f"{len({x.variant_key for x in e})} Varianten aus fuenf Folds derselben "
        "Konfiguration"
    )


def test_notiz_mit_vorangestelltem_text_bleibt_unterscheidbar(log, cfg):
    """Was vor der Foldnummer steht, benennt die Hypothese und muss bleiben."""
    for note in ("H1/boosting/beide h=6 thr=0.00 Fold 0",
                 "H1/boosting/beide h=6 thr=0.10 Fold 0",
                 "H1/boosting/beide h=6 thr=0.00 Fold 1"):
        e = _entry(cfg, sharpe=1.0, seed=42, kind="supervised")
        e.note = note
        log.append(e)
    schluessel = {x.variant_key for x in log.entries()}
    assert len(schluessel) == 2, schluessel


def test_dedupe_folds_ersetzt_den_probelauf(cfg):
    """Probelauf und vollstaendiger Lauf duerfen Folds nicht doppelt zaehlen.

    Beide schreiben denselben Variantenschluessel. Ohne Entdoppelung zaehlen
    die ersten Folds zweimal und verschieben den Median -- einmal hat das
    einen Median von +1,45 als +1,58 ausgewiesen.
    """
    from rlmt5.experiment_log import dedupe_folds

    def mach(nr, sharpe):
        e = _entry(cfg, sharpe=sharpe, seed=1)
        e.variant = "V"
        e.note = f"H1/x Fold {nr}"
        return e

    eintraege = ([mach(n, 5.0) for n in (1, 2, 3)]          # Probelauf
                 + [mach(n, 0.0) for n in (1, 2, 3, 4, 5)])  # voller Lauf
    behalten, entfernt = dedupe_folds(eintraege)
    assert entfernt == 3
    assert len(behalten) == 5
    assert sorted(e.sharpe for e in behalten) == [0.0] * 5, (
        "der spaetere Lauf muss den Probelauf ersetzen, nicht ergaenzen")


def test_dedupe_folds_laesst_eintraege_ohne_foldnummer_stehen(cfg):
    from rlmt5.experiment_log import dedupe_folds

    def mach(note, sharpe):
        e = _entry(cfg, sharpe=sharpe, seed=1)
        e.variant = "V"
        e.note = note
        return e

    eintraege = [mach("Validierung", 1.0), mach("Validierung", 2.0),
                 mach("H1 Fold 1", 3.0)]
    behalten, entfernt = dedupe_folds(eintraege)
    assert entfernt == 0, "ohne Foldnummer ist Gleichheit nicht entscheidbar"
    assert len(behalten) == 3


def test_dedupe_folds_trennt_verschiedene_varianten(cfg):
    from rlmt5.experiment_log import dedupe_folds

    def mach(variant, sharpe):
        e = _entry(cfg, sharpe=sharpe, seed=1)
        e.variant = variant
        e.note = "H1/x Fold 1"
        return e

    behalten, entfernt = dedupe_folds([mach("A", 1.0), mach("B", 2.0)])
    assert entfernt == 0
    assert len(behalten) == 2
