"""Zeitliche Aufteilung der Historie.

Zwei Dinge werden hier erzwungen:

1. **Der finale Out-of-Sample-Block bleibt gesperrt.** Solange
   ``walkforward.final_oos.locked`` gesetzt ist, gibt :func:`development_range`
   nur den Bereich davor heraus. Jede Trainings- und
   Validierungsroutine arbeitet ausschliesslich auf diesem Bereich. Der
   OOS-Block wird erst nach einer bewussten, einmaligen Freigabe angefasst -
   das ist der einzige Teil der Historie, auf dem das Ergebnis nicht durch
   Modellauswahl verfaelscht ist.

2. **Purge/Embargo zwischen den Fenstern.** Zwischen Trainings- und
   Validierungsfenster liegt eine Luecke von ``walkforward.purge`` Bars.
   Ohne sie teilen sich benachbarte Fenster die Indikator-Rueckschau: ein
   Feature am Anfang des Validierungsfensters haengt noch von Bars ab, die
   im Trainingsfenster lagen.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Config


class OOSLockedError(RuntimeError):
    """Zugriff auf den gesperrten Out-of-Sample-Block."""


@dataclass(frozen=True)
class Range:
    start: int
    end: int        # exklusiv

    @property
    def length(self) -> int:
        return self.end - self.start

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"Ungueltiger Bereich [{self.start}, {self.end}).")


@dataclass(frozen=True)
class Fold:
    """Ein Walk-Forward-Fold mit Purge zwischen den Fenstern."""

    number: int
    train: Range
    val: Range
    test: Range

    def contains(self, index: int) -> str | None:
        for name, rng in (("train", self.train), ("val", self.val), ("test", self.test)):
            if rng.start <= index < rng.end:
                return name
        return None


def final_oos_range(n_bars: int, cfg: Config) -> Range | None:
    """Der gesperrte Endblock, oder None wenn deaktiviert."""
    oos = cfg.walkforward.final_oos
    if not oos.enabled or oos.fraction <= 0.0:
        return None
    size = int(round(n_bars * float(oos.fraction)))
    if size <= 0:
        return None
    return Range(start=n_bars - size, end=n_bars)


def development_range(n_bars: int, cfg: Config) -> Range:
    """Der Bereich, auf dem entwickelt werden darf.

    Bei gesperrtem OOS-Block endet er vor dessen Beginn, abzueglich des
    Purge-Abstands, damit auch die Indikator-Rueckschau des OOS-Blocks keine
    Bars beruehrt, die zum Trainieren verwendet wurden.
    """
    oos = final_oos_range(n_bars, cfg)
    if oos is None:
        return Range(0, n_bars)
    purge = cfg.resolved.walkforward.purge
    end = max(0, oos.start - purge)
    if end <= 0:
        raise ValueError(
            f"Nach Abzug des OOS-Blocks ({oos.length} Bars) und des Purge ({purge} Bars) "
            f"bleibt kein Entwicklungsbereich von {n_bars} Bars uebrig."
        )
    return Range(0, end)


def assert_oos_untouched(ranges: list[Range], n_bars: int, cfg: Config) -> None:
    """Pruefen, dass kein Bereich in den gesperrten OOS-Block hineinreicht."""
    oos = final_oos_range(n_bars, cfg)
    if oos is None or not cfg.walkforward.final_oos.locked:
        return
    for rng in ranges:
        if rng.start < oos.end and oos.start < rng.end:
            raise OOSLockedError(
                f"Bereich [{rng.start}, {rng.end}) ueberschneidet den gesperrten "
                f"Out-of-Sample-Block [{oos.start}, {oos.end}). Solange "
                f"walkforward.final_oos.locked gesetzt ist, darf er nicht benutzt werden. "
                f"Eine Freigabe ist einmalig und endgueltig: danach ist jede weitere "
                f"Modellauswahl auf diesen Daten nicht mehr unverzerrt."
            )


def simple_train_val_split(
    n_bars: int, cfg: Config, *, val_fraction: float | None = None
) -> tuple[Range, Range]:
    """Chronologischer Train/Val-Split innerhalb des Entwicklungsbereichs.

    Ohne ``val_fraction`` ist das Validierungsfenster so lang wie
    ``walkforward.val_window``. Das ist bewusst dieselbe Laenge, mit der im
    Walk-Forward validiert wird: Early Stopping soll auf einem Fenster
    entscheiden, das der spaeteren Validierung entspricht, nicht auf einem
    um ein Mehrfaches groesseren. Ein zu grosses Fenster verteuert ausserdem
    jede Auswertung waehrend des Trainings erheblich.

    ``val_fraction`` ueberschreibt das mit einem Anteil des
    Entwicklungsbereichs.
    """
    dev = development_range(n_bars, cfg)
    purge = cfg.resolved.walkforward.purge
    if val_fraction is None:
        val_len = cfg.resolved.walkforward.val_window
    else:
        val_len = int(round(dev.length * val_fraction))
    val_len = min(val_len, max(1, dev.length - purge - 1))
    if val_len <= 0:
        raise ValueError(
            f"Kein Validierungsfenster moeglich: Entwicklungsbereich {dev.length} Bars."
        )
    val = Range(dev.end - val_len, dev.end)
    train = Range(dev.start, max(dev.start, val.start - purge))
    if train.length <= 0:
        raise ValueError(
            f"Kein Trainingsfenster uebrig: Entwicklungsbereich {dev.length} Bars, "
            f"Validierung {val_len} Bars, Purge {purge} Bars."
        )
    assert_oos_untouched([train, val], n_bars, cfg)
    return train, val


def walk_forward_folds(n_bars: int, cfg: Config) -> list[Fold]:
    """Rollierende Folds: Train -> Purge -> Val -> Purge -> Test, dann vorwaerts.

    Die Folds liegen vollstaendig im Entwicklungsbereich; der gesperrte
    OOS-Block wird nie beruehrt.
    """
    dev = development_range(n_bars, cfg)
    wf = cfg.resolved.walkforward
    folds: list[Fold] = []
    cursor = dev.start
    number = 0
    while True:
        train = Range(cursor, cursor + wf.train_window)
        val = Range(train.end + wf.purge, train.end + wf.purge + wf.val_window)
        test = Range(val.end + wf.purge, val.end + wf.purge + wf.test_window)
        if test.end > dev.end:
            break
        folds.append(Fold(number=number, train=train, val=val, test=test))
        number += 1
        cursor += wf.step
    if len(folds) < cfg.walkforward.min_folds:
        raise ValueError(
            f"Nur {len(folds)} Walk-Forward-Folds moeglich, mindestens "
            f"{cfg.walkforward.min_folds} verlangt. Entwicklungsbereich {dev.length} Bars, "
            f"Fold-Spanne {wf.fold_span} Bars, Schritt {wf.step} Bars. "
            f"Fenster verkleinern oder mehr Historie laden."
        )
    assert_oos_untouched([f.train for f in folds] + [f.val for f in folds]
                         + [f.test for f in folds], n_bars, cfg)
    return folds
