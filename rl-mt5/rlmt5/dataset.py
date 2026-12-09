"""Vorberechnete Arrays fuer das Environment.

Das Environment soll im Schritt keine pandas-Operationen ausfuehren. Hier
wird deshalb alles einmal in numpy-Arrays uebersetzt: skalierte Features,
Preise, ATR, Rollover-Ereignisse und die Liste handelbarer Segmente.

Die Trennung hat einen zweiten Zweck: der Scaler wird AUSSERHALB gefittet
(auf dem Trainingsfenster) und hier nur angewendet. Ein Dataset kann damit
nie versehentlich seinen eigenen Scaler fitten.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import Config
from .costs import rollovers_in_bar
from .data_quality import Segment
from .features import FeatureScaler, active_features, compute_features, valid_mask


@dataclass(frozen=True)
class EnvDataset:
    """Alles, was das Environment zur Laufzeit braucht."""

    features: np.ndarray        # (T, F) float32, skaliert und geclippt
    open_: np.ndarray           # (T,) float64
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    atr: np.ndarray             # (T,) float64, Preiseinheit
    rollovers: np.ndarray       # (T,) int64, Ereignisse INNERHALB der Bar
    valid: np.ndarray           # (T,) bool, Feature-Zeile brauchbar
    index: pd.DatetimeIndex
    segments: tuple[Segment, ...]
    feature_names: tuple[str, ...]
    timeframe: str
    symbol: str

    @property
    def n_bars(self) -> int:
        return len(self.close)

    @property
    def n_features(self) -> int:
        return self.features.shape[1]

    def tradable_segments(self, min_bars: int) -> tuple[Segment, ...]:
        """Segmente, in denen alle Feature-Zeilen gueltig sind und die
        mindestens ``min_bars`` lang sind."""
        out: list[Segment] = []
        for seg in self.segments:
            sub = self.valid[seg.start:seg.end]
            if sub.size == 0:
                continue
            # Erste gueltige Zeile innerhalb des Segments suchen; davor liegt
            # der Feature-Warmup, der nicht gehandelt werden darf.
            first = int(np.argmax(sub)) if sub.any() else -1
            if first < 0:
                continue
            start = seg.start + first
            if not self.valid[start:seg.end].all():
                # Luecken in der Gueltigkeit (z. B. flache Bars mit ATR 0):
                # in zusammenhaengende Teilstuecke zerlegen.
                flags = self.valid[start:seg.end]
                edges = np.flatnonzero(np.diff(flags.astype(np.int8)) != 0) + 1
                bounds = [0, *edges.tolist(), len(flags)]
                for lo, hi in zip(bounds[:-1], bounds[1:]):
                    if flags[lo] and (hi - lo) >= min_bars:
                        out.append(Segment(
                            start=start + lo, end=start + hi,
                            start_time=str(self.index[start + lo]),
                            end_time=str(self.index[start + hi - 1]),
                        ))
                continue
            if (seg.end - start) >= min_bars:
                out.append(Segment(start=start, end=seg.end,
                                   start_time=str(self.index[start]),
                                   end_time=str(self.index[seg.end - 1])))
        return tuple(out)

    def slice(self, start: int, end: int) -> "EnvDataset":
        """Teilbereich als eigenes Dataset.

        Segmente werden auf den Bereich beschnitten. Positionsindizes sind
        danach relativ zum neuen Anfang.
        """
        if not 0 <= start < end <= self.n_bars:
            raise ValueError(f"Ungueltiger Bereich [{start}, {end}) fuer {self.n_bars} Bars.")
        segs: list[Segment] = []
        for seg in self.segments:
            lo, hi = max(seg.start, start), min(seg.end, end)
            if hi - lo <= 0:
                continue
            segs.append(Segment(start=lo - start, end=hi - start,
                                start_time=str(self.index[lo]),
                                end_time=str(self.index[hi - 1])))
        return EnvDataset(
            features=self.features[start:end],
            open_=self.open_[start:end],
            high=self.high[start:end],
            low=self.low[start:end],
            close=self.close[start:end],
            atr=self.atr[start:end],
            rollovers=self.rollovers[start:end],
            valid=self.valid[start:end],
            index=self.index[start:end],
            segments=tuple(segs),
            feature_names=self.feature_names,
            timeframe=self.timeframe,
            symbol=self.symbol,
        )


def build_dataset(
    df: pd.DataFrame,
    cfg: Config,
    scaler: FeatureScaler,
    *,
    segments: tuple[Segment, ...] | None = None,
) -> EnvDataset:
    """Dataset aus OHLCV-Daten und einem BEREITS GEFITTETEN Scaler bauen.

    ``scaler`` muss auf dem Trainingsfenster gefittet sein. Diese Funktion
    fittet nicht - so kann aus Versehen kein Leakage entstehen.
    """
    res = cfg.resolved
    feats = compute_features(df, res.features, cfg.features.set)
    expected = active_features(cfg.features.set)
    if list(feats.columns) != expected:                          # pragma: no cover
        raise ValueError(f"Feature-Spalten unerwartet: {list(feats.columns)} != {expected}")

    scaled = scaler.transform(feats)
    valid = valid_mask(scaled)
    arr = np.nan_to_num(scaled.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    atr = ind.atr(high, low, close, res.features.atr)
    valid = valid & np.isfinite(atr) & (atr > 0.0)

    profile = cfg.cost_profile
    interval = profile.swap.funding_interval_hours if profile.swap.mode == "funding_rate" else None
    rolls = rollovers_in_bar(
        df.index, rollover_hour=profile.swap.rollover_hour_broker, interval_hours=interval,
    )

    if segments is None:
        segments = (Segment(start=0, end=len(df), start_time=str(df.index[0]),
                            end_time=str(df.index[-1])),)

    return EnvDataset(
        features=arr,
        open_=df["open"].to_numpy(dtype=np.float64),
        high=high, low=low, close=close,
        atr=np.nan_to_num(atr, nan=0.0),
        rollovers=rolls,
        valid=valid,
        index=df.index,
        segments=tuple(segments),
        feature_names=tuple(scaled.columns),
        timeframe=cfg.timeframe,
        symbol=cfg.data.symbol if cfg.data.source != "mt5" else cfg.data.mt5_symbol,
    )


def segments_from_report(path: str) -> tuple[Segment, ...]:
    """Segmente aus einem Qualitaetsreport-JSON laden."""
    import json
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(Segment(**s) for s in data["segments"])
