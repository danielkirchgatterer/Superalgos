"""Timeframe-Registry und TF-Skalierung.

Einzige Stelle, an der Zeit in Bars umgerechnet wird. Jede andere Komponente
fragt hier nach, statt selbst zu rechnen. Damit genuegt das Aendern von
``timeframe`` in der Config, um Feature-Fenster, Episodenlaengen,
Walk-Forward-Fenster, Haltedauer-Limits und die Annualisierung der
Kennzahlen konsistent mitzuziehen.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

_DUR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]+)\s*$")

# Unterstuetzte Einheiten -> Minuten
_UNIT_MINUTES: dict[str, float] = {
    "m": 1.0, "min": 1.0, "mins": 1.0, "minute": 1.0, "minutes": 1.0,
    "h": 60.0, "hr": 60.0, "hour": 60.0, "hours": 60.0,
    "d": 1440.0, "day": 1440.0, "days": 1440.0,
    "w": 10080.0, "week": 10080.0, "weeks": 10080.0,
    "mo": 43200.0, "month": 43200.0, "months": 43200.0,   # 30 Tage
    "y": 525600.0, "year": 525600.0, "years": 525600.0,   # 365 Tage
}

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent.parent / "config" / "timeframes.yaml"


class TimeframeError(ValueError):
    """Unbekannter Timeframe oder unparsbare Zeitangabe."""


def parse_duration_minutes(value: str) -> float:
    """``"90d"`` -> 129600.0 Minuten.

    Akzeptiert m/min, h, d, w, mo (30 d), y (365 d). Monate und Jahre sind
    bewusst feste Vielfache, damit die Umrechnung deterministisch bleibt.
    """
    match = _DUR_RE.match(value)
    if not match:
        raise TimeframeError(
            f"Zeitangabe {value!r} nicht parsbar. Erwartet z. B. '30m', '4h', '90d', '1y'."
        )
    number, unit = match.group(1), match.group(2).lower()
    if unit not in _UNIT_MINUTES:
        raise TimeframeError(
            f"Unbekannte Zeiteinheit {unit!r} in {value!r}. Erlaubt: {sorted(set(_UNIT_MINUTES))}"
        )
    return float(number) * _UNIT_MINUTES[unit]


@dataclass(frozen=True)
class Timeframe:
    """Ein aufgeloester Timeframe inklusive aller abgeleiteten Groessen."""

    name: str
    minutes: int
    mt5_timeframe: str
    binance_interval: str
    minutes_per_day: int = 1440
    days_per_year: int = 365

    # -- abgeleitete Groessen ------------------------------------------------
    @property
    def bars_per_day(self) -> float:
        return self.minutes_per_day / self.minutes

    @property
    def bars_per_year(self) -> float:
        """Erwartete Bars pro Jahr. Basis jeder Annualisierung."""
        return self.bars_per_day * self.days_per_year

    @property
    def annualization_sqrt(self) -> float:
        """Faktor fuer Sharpe/Sortino: sqrt(bars_per_year)."""
        return math.sqrt(self.bars_per_year)

    @property
    def pandas_rule(self) -> str:
        """Resample-Regel fuer pandas, z. B. '60min'."""
        return f"{self.minutes}min"

    @property
    def seconds(self) -> int:
        return self.minutes * 60

    # -- Umrechnung ----------------------------------------------------------
    def to_bars(self, value: int | float | str, *, minimum: int = 1) -> int:
        """Beliebige Zeit- oder Barangabe in Bars dieses TF.

        ``int``/``float`` werden als Bars interpretiert und nur gerundet.
        ``str`` wird als Kalenderzeit geparst und durch ``minutes`` geteilt.
        Das Ergebnis ist immer >= ``minimum`` (Default 1), damit abgeleitete
        Fenster auf grossen TFs nicht auf 0 kollabieren.
        """
        if isinstance(value, bool):
            raise TimeframeError(f"Bool {value!r} ist keine gueltige Zeitangabe.")
        if isinstance(value, (int, float)):
            bars = int(round(float(value)))
        elif isinstance(value, str):
            bars = int(round(parse_duration_minutes(value) / self.minutes))
        else:
            raise TimeframeError(f"Typ {type(value)!r} nicht als Zeitangabe nutzbar.")
        return max(bars, minimum)

    def bars_to_minutes(self, bars: int) -> int:
        return int(bars) * self.minutes

    def scale_period_checked(self, value: int | float | str, *, mode: str,
                             reference: "Timeframe | None" = None,
                             minimum: int = 2) -> tuple[int, bool]:
        """Wie :meth:`scale_period`, gibt zusaetzlich zurueck, ob auf ``minimum``
        geklemmt wurde. Ein Klemmen bedeutet, dass die gewuenschte Periode
        kuerzer ist als dieser Timeframe aufloesen kann - das veraendert die
        Semantik des Features stillschweigend und muss gemeldet werden."""
        raw = self.scale_period(value, mode=mode, reference=reference, minimum=1)
        return max(raw, minimum), raw < minimum

    def scale_period(self, value: int | float | str, *, mode: str, reference: "Timeframe | None" = None,
                     minimum: int = 2) -> int:
        """Indikatorperiode aufloesen.

        mode='bars': ``int`` bleibt unveraendert (TF-unabhaengig in Bars).
        mode='time': ``int`` wird als Bars des Referenz-TF gelesen und in
                     Kalenderzeit umgerechnet, damit die Periode ueber TFs
                     denselben Zeitraum abdeckt.
        Ein explizites ``str`` ("14d") wird in beiden Modi als Zeit gelesen.
        """
        if isinstance(value, str):
            return self.to_bars(value, minimum=minimum)
        if mode == "bars":
            return max(int(round(float(value))), minimum)
        if mode == "time":
            ref = reference or REFERENCE_TIMEFRAME_FOR_TIME_MODE
            minutes = float(value) * ref.minutes
            return max(int(round(minutes / self.minutes)), minimum)
        raise TimeframeError(f"period_mode {mode!r} unbekannt. Erlaubt: 'bars', 'time'.")


class TimeframeRegistry:
    """Alle bekannten Timeframes aus ``config/timeframes.yaml``."""

    def __init__(self, timeframes: Mapping[str, Timeframe], minutes_per_day: int, days_per_year: int):
        self._timeframes = dict(timeframes)
        self.minutes_per_day = minutes_per_day
        self.days_per_year = days_per_year

    @classmethod
    def load(cls, path: str | Path | None = None) -> "TimeframeRegistry":
        path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        hours = raw.get("market_hours", {}) or {}
        minutes_per_day = int(hours.get("minutes_per_day", 1440))
        days_per_year = int(hours.get("days_per_year", 365))
        tfs: dict[str, Timeframe] = {}
        for name, spec in (raw.get("timeframes") or {}).items():
            tfs[name.upper()] = Timeframe(
                name=name.upper(),
                minutes=int(spec["minutes"]),
                mt5_timeframe=str(spec["mt5_timeframe"]),
                binance_interval=str(spec["binance_interval"]),
                minutes_per_day=minutes_per_day,
                days_per_year=days_per_year,
            )
        if not tfs:
            raise TimeframeError(f"Keine Timeframes in {path} definiert.")
        return cls(tfs, minutes_per_day, days_per_year)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.upper() in self._timeframes

    def __iter__(self):
        return iter(self._timeframes.values())

    @property
    def names(self) -> list[str]:
        return sorted(self._timeframes, key=lambda n: self._timeframes[n].minutes)

    def get(self, name: str) -> Timeframe:
        key = str(name).upper()
        if key not in self._timeframes:
            raise TimeframeError(f"Timeframe {name!r} unbekannt. Verfuegbar: {self.names}")
        return self._timeframes[key]


# Referenz fuer period_mode='time': numerische Perioden in der Config sind als
# H1-Bars gemeint und werden auf andere TFs zeitaequivalent umgerechnet.
REFERENCE_TIMEFRAME_FOR_TIME_MODE = Timeframe(
    name="H1", minutes=60, mt5_timeframe="TIMEFRAME_H1", binance_interval="1h"
)


def get_timeframe(name: str, registry: TimeframeRegistry | None = None) -> Timeframe:
    return (registry or TimeframeRegistry.load()).get(name)
