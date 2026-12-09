"""Datenintegritaet: Luecken, Duplikate, fehlerhafte Bars, Segmentierung.

Ergebnis ist ein :class:`QualityReport`, der als JSON neben den Daten
abgelegt wird, sowie eine Liste zusammenhaengender ``Segmente``. Segmente
sind der entscheidende Teil: eine Episode oder ein Feature-Fenster darf
niemals ueber eine Datenluecke hinweglaufen, weil sonst ein Return
berechnet wuerde, den es am Markt nie gab.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .timeframe import Timeframe


@dataclass(frozen=True)
class Segment:
    """Zusammenhaengender Bereich ohne relevante Luecke (Positionsindizes)."""

    start: int
    end: int          # exklusiv
    start_time: str
    end_time: str

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class QualityReport:
    symbol: str
    timeframe: str
    source: str
    bars: int
    first_bar: str
    last_bar: str
    expected_bars: int
    coverage: float
    duplicates_removed: int
    gaps: int
    gap_bars_total: int
    largest_gap_bars: int
    gap_examples: list[dict] = field(default_factory=list)
    ohlc_violations: int = 0
    ohlc_violation_examples: list[dict] = field(default_factory=list)
    nonpositive_prices: int = 0
    zero_volume_bars: int = 0
    flat_bars: int = 0
    outlier_returns: int = 0
    outlier_examples: list[dict] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    resample_incomplete_bars: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def usable_bars(self) -> int:
        return sum(s.length for s in self.segments)

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["segments"] = [asdict(s) for s in self.segments]
        payload["usable_bars"] = self.usable_bars
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def summary(self) -> str:
        lines = [
            f"{self.symbol} {self.timeframe} ({self.source})",
            f"  Bars              {self.bars:,} von {self.expected_bars:,} erwartet "
            f"({self.coverage*100:.2f} % Abdeckung)",
            f"  Zeitraum          {self.first_bar} .. {self.last_bar}",
            f"  Duplikate         {self.duplicates_removed:,} entfernt",
            f"  Luecken           {self.gaps:,} (fehlende Bars insgesamt {self.gap_bars_total:,}, "
            f"groesste {self.largest_gap_bars:,})",
            f"  OHLC-Verletzungen {self.ohlc_violations:,}",
            f"  Preis <= 0        {self.nonpositive_prices:,}",
            f"  Volumen == 0      {self.zero_volume_bars:,}",
            f"  Flache Bars       {self.flat_bars:,} (o=h=l=c)",
            f"  Return-Ausreisser {self.outlier_returns:,}",
            f"  Segmente          {len(self.segments)} (nutzbare Bars {self.usable_bars:,})",
        ]
        if self.resample_incomplete_bars:
            lines.append(f"  Unvollst. Aggregate verworfen {self.resample_incomplete_bars:,}")
        lines.extend(f"  Hinweis: {n}" for n in self.notes)
        return "\n".join(lines)


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)


def check_and_segment(
    df: pd.DataFrame,
    timeframe: Timeframe,
    *,
    symbol: str,
    source: str,
    max_gap_bars: int = 3,
    max_abs_return_atr: float = 15.0,
    atr_period: int = 14,
    drop_duplicates: bool = True,
    fail_on_ohlc_violation: bool = False,
    min_segment_bars: int = 0,
    resample_incomplete_bars: int = 0,
) -> tuple[pd.DataFrame, QualityReport]:
    """Pruefen, bereinigen, segmentieren.

    Reihenfolge ist bewusst: erst Duplikate, dann strukturelle Fehler, dann
    Segmentierung. Ausreisser werden nur MARKIERT, nicht entfernt - ein
    echter Flash-Crash ist Marktrealitaet und darf nicht wegretuschiert
    werden, sonst trainiert der Agent auf einer geglaetteten Welt.
    """
    if df.empty:
        raise ValueError("check_and_segment auf leerem DataFrame.")
    out = df.sort_index()
    notes: list[str] = []

    # 1) Duplikate
    dup_mask = out.index.duplicated(keep="first")
    duplicates = int(dup_mask.sum())
    if duplicates and drop_duplicates:
        out = out[~dup_mask]
    elif duplicates:
        notes.append(f"{duplicates} doppelte Zeitstempel belassen (drop_duplicates=false).")

    # 2) Nicht-positive Preise -> entfernen (keine handelbare Bar)
    price_cols = ["open", "high", "low", "close"]
    nonpos_mask = (out[price_cols] <= 0).any(axis=1) | out[price_cols].isna().any(axis=1)
    nonpositive = int(nonpos_mask.sum())
    if nonpositive:
        out = out[~nonpos_mask]
        notes.append(f"{nonpositive} Bars mit Preis <= 0 oder NaN entfernt.")

    # 3) OHLC-Konsistenz
    viol_mask = (
        (out["high"] < out["low"])
        | (out["open"] > out["high"]) | (out["open"] < out["low"])
        | (out["close"] > out["high"]) | (out["close"] < out["low"])
    )
    violations = int(viol_mask.sum())
    viol_examples = [
        {"time": str(t), **{c: float(out.at[t, c]) for c in price_cols}}
        for t in out.index[viol_mask][:5]
    ]
    if violations:
        if fail_on_ohlc_violation:
            raise ValueError(
                f"{violations} OHLC-Verletzungen in {symbol} {timeframe.name}. "
                f"Beispiele: {viol_examples}"
            )
        out = out[~viol_mask]
        notes.append(f"{violations} Bars mit OHLC-Verletzung entfernt.")

    # 4) Volumen / flache Bars (nur melden)
    zero_volume = int((out["volume"] <= 0).sum()) if "volume" in out.columns else 0
    flat = int(((out["open"] == out["high"]) & (out["high"] == out["low"])
                & (out["low"] == out["close"])).sum())
    if flat:
        notes.append(f"{flat} vollstaendig flache Bars (o=h=l=c) - typisch fuer Feed-Ausfaelle.")

    # 5) Return-Ausreisser relativ zur ATR (nur markieren)
    tr = _true_range(out)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    bar_move = (out["close"] - out["close"].shift(1)).abs()
    ratio = bar_move / atr.replace(0.0, np.nan)
    outlier_mask = ratio > max_abs_return_atr
    outliers = int(outlier_mask.fillna(False).sum())
    outlier_examples = [
        {"time": str(t), "move": float(bar_move.at[t]), "atr": float(atr.at[t]),
         "ratio_atr": float(ratio.at[t])}
        for t in out.index[outlier_mask.fillna(False)][:5]
    ]
    out["is_outlier"] = outlier_mask.fillna(False).to_numpy()

    # 6) Luecken und Segmentierung
    step = pd.Timedelta(minutes=timeframe.minutes)
    deltas = out.index.to_series().diff()
    missing = (deltas / step).round().fillna(1.0).astype("int64") - 1
    gap_positions = np.flatnonzero(missing.to_numpy() > max_gap_bars)
    gaps = int(len(gap_positions))
    gap_bars_total = int(missing[missing > 0].sum())
    largest_gap = int(missing.max()) if len(missing) else 0
    gap_examples = [
        {"before": str(out.index[max(pos - 1, 0)]), "after": str(out.index[pos]),
         "missing_bars": int(missing.iloc[pos])}
        for pos in gap_positions[:5]
    ]

    bounds = [0, *gap_positions.tolist(), len(out)]
    segments: list[Segment] = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi - lo <= min_segment_bars:
            continue
        segments.append(Segment(
            start=int(lo), end=int(hi),
            start_time=str(out.index[lo]), end_time=str(out.index[hi - 1]),
        ))

    expected = int(round((out.index[-1] - out.index[0]) / step)) + 1
    report = QualityReport(
        symbol=symbol,
        timeframe=timeframe.name,
        source=source,
        bars=int(len(out)),
        first_bar=str(out.index[0]),
        last_bar=str(out.index[-1]),
        expected_bars=expected,
        coverage=float(len(out) / expected) if expected else 0.0,
        duplicates_removed=duplicates if drop_duplicates else 0,
        gaps=gaps,
        gap_bars_total=gap_bars_total,
        largest_gap_bars=largest_gap,
        gap_examples=gap_examples,
        ohlc_violations=violations,
        ohlc_violation_examples=viol_examples,
        nonpositive_prices=nonpositive,
        zero_volume_bars=zero_volume,
        flat_bars=flat,
        outlier_returns=outliers,
        outlier_examples=outlier_examples,
        segments=segments,
        resample_incomplete_bars=int(resample_incomplete_bars),
        notes=notes,
    )
    return out, report


def compare_sources(
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    *,
    max_median_rel_dev: float = 0.005,
) -> dict[str, float | bool | int]:
    """Zwei Feeds auf gemeinsamen Zeitstempeln vergleichen.

    Dient dazu, Broker-Daten gegen eine unabhaengige Quelle zu pruefen,
    bevor ein Modell auf ihnen trainiert wird.
    """
    joined = primary[["close"]].join(secondary[["close"]], how="inner", lsuffix="_a", rsuffix="_b")
    if joined.empty:
        return {"overlapping_bars": 0, "passed": False, "median_rel_dev": float("nan")}
    rel = ((joined["close_a"] - joined["close_b"]).abs() / joined["close_b"])
    median = float(rel.median())
    return {
        "overlapping_bars": int(len(joined)),
        "median_rel_dev": median,
        "p99_rel_dev": float(rel.quantile(0.99)),
        "max_rel_dev": float(rel.max()),
        "passed": bool(median <= max_median_rel_dev),
    }
