"""Kausale Indikatoren mit exakt dokumentierter Rekursion.

Jede Funktion hier nutzt ausschliesslich Daten bis einschliesslich Bar ``t``.
Es gibt kein ``shift(-n)``, kein ``center=True`` und kein Rueckwaerts-Fuellen.

Die Rekursionen sind so formuliert, dass sie in MQL5 Zeile fuer Zeile
nachgebaut werden koennen (siehe ``mql5/Include/RLFeatures.mqh`` und
``docs/PARITY.md``). Deshalb werden hier eigene Implementierungen verwendet
und nicht die von MT5 mitgelieferten Indikator-Handles: deren
Initialisierung ist nicht in allen Builds identisch dokumentiert, und eine
unsichere Initialisierung ist die haeufigste Ursache fuer
Paritaetsabweichungen zwischen Backtest und Live-Betrieb.

Konventionen
------------
Wilder-Glaettung (ATR, RSI)
    ``seed  = mean(x[0:p])``                     (einfacher Mittelwert)
    ``y[i]  = (y[i-1] * (p - 1) + x[i]) / p``    fuer i >= p
    Der erste definierte Wert liegt bei Index ``p - 1``.

EMA (MACD)
    ``alpha = 2 / (p + 1)``
    ``y[0]  = x[0]``
    ``y[i]  = alpha * x[i] + (1 - alpha) * y[i-1]``

Standardabweichung (Bollinger)
    Populationsvariante (Division durch ``p``, nicht ``p - 1``) - so rechnet
    MT5' iBands.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """True Range. ``tr[0]`` ist ``high[0] - low[0]`` (kein Vorgaenger-Close)."""
    tr = np.empty_like(close, dtype=np.float64)
    tr[0] = high[0] - low[0]
    if len(close) > 1:
        prev = close[:-1]
        tr[1:] = np.maximum.reduce([
            high[1:] - low[1:],
            np.abs(high[1:] - prev),
            np.abs(low[1:] - prev),
        ])
    return tr


def wilder(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder-Glaettung. Index < period-1 ist NaN."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period or period < 1:
        return out
    out[period - 1] = float(np.mean(values[:period]))
    inv = 1.0 / period
    acc = out[period - 1]
    for i in range(period, n):
        acc = (acc * (period - 1) + values[i]) * inv
        out[i] = acc
    return out


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    return wilder(true_range(high, low, close), period)


def ema(values: np.ndarray, period: int) -> np.ndarray:
    """EMA, mit ``y[0] = x[0]`` initialisiert."""
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = values[0]
    for i in range(1, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def rsi(close: np.ndarray, period: int) -> np.ndarray:
    """RSI nach Wilder, Werte in [0, 100]. Index < period ist NaN.

    Bei ``avg_loss == 0`` ist der RSI definitionsgemaess 100; bei
    ``avg_gain == 0`` ist er 0. Beide Faelle werden explizit behandelt,
    damit keine Inf/NaN in die Features gelangen.
    """
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0.0, delta, 0.0)
    loss = np.where(delta < 0.0, -delta, 0.0)

    avg_gain = float(np.mean(gain[1:period + 1]))
    avg_loss = float(np.mean(loss[1:period + 1]))
    inv = 1.0 / period

    def _rsi_value(g: float, l: float) -> float:
        if l <= 0.0:
            return 100.0 if g > 0.0 else 50.0
        if g <= 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + g / l)

    out[period] = _rsi_value(avg_gain, avg_loss)
    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gain[i]) * inv
        avg_loss = (avg_loss * (period - 1) + loss[i]) * inv
        out[i] = _rsi_value(avg_gain, avg_loss)
    return out


def macd(close: np.ndarray, fast: int, slow: int, signal: int) -> tuple[np.ndarray, np.ndarray]:
    """MACD-Linie und Signallinie.

    Die Signallinie ist eine EMA auf der MACD-Linie. Weil die MACD-Linie
    selbst bei Index 0 beginnt, ist auch die Signallinie ab Index 0 definiert;
    die ersten ``slow + signal`` Werte sind jedoch durch die Initialisierung
    verzerrt und werden vom Warmup verworfen (siehe
    ``ResolvedFeatures.warmup_bars``).
    """
    line = ema(close, fast) - ema(close, slow)
    return line, ema(line, signal)


def sma(values: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(values, dtype="float64")
    return s.rolling(period, min_periods=period).mean().to_numpy()


def rolling_std_population(values: np.ndarray, period: int) -> np.ndarray:
    """Populations-Standardabweichung (ddof=0), wie in MT5' iBands."""
    s = pd.Series(values, dtype="float64")
    return s.rolling(period, min_periods=period).std(ddof=0).to_numpy()


def bollinger(close: np.ndarray, period: int, n_std: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mid = sma(close, period)
    dev = rolling_std_population(close, period) * n_std
    return mid - dev, mid, mid + dev


def rolling_zscore(values: np.ndarray, period: int) -> np.ndarray:
    """Z-Score ueber ein rueckwaertsgerichtetes Fenster inklusive Bar t.

    Bei konstanter Reihe (std == 0) ist das Ergebnis 0, nicht Inf.
    """
    s = pd.Series(values, dtype="float64")
    mean = s.rolling(period, min_periods=period).mean()
    std = s.rolling(period, min_periods=period).std(ddof=0)
    z = (s - mean) / std.replace(0.0, np.nan)
    return z.where(std > 0.0, 0.0).to_numpy()


# ---------------------------------------------------------------------------
# Zusaetzliche Bausteine fuer den zweiten Merkmalssatz.
#
# Die Diagnose aus dem ersten Walk-Forward war: die zehn Standardindikatoren
# auf Preis und Volumen tragen kein Signal, das Buy-and-Hold ueberlegen ist --
# auch ohne Transaktionskosten nur Muenzwurf. Alle Bausteine hier sind
# kausal (kein Blick nach vorn), preisunabhaengig normalisierbar und in MQL5
# mit denselben Rekursionen reproduzierbar.
# ---------------------------------------------------------------------------

def rolling_max(values: np.ndarray, period: int) -> np.ndarray:
    """Hoechster Wert der letzten ``period`` Bars, aktuelle eingeschlossen."""
    return _rolling(values, period, np.max)


def rolling_min(values: np.ndarray, period: int) -> np.ndarray:
    """Tiefster Wert der letzten ``period`` Bars, aktuelle eingeschlossen."""
    return _rolling(values, period, np.min)


def _rolling(values: np.ndarray, period: int, fn) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if period < 1:
        return out
    for i in range(period - 1, n):
        fenster = values[i - period + 1:i + 1]
        if np.isnan(fenster).any():
            continue
        out[i] = float(fn(fenster))
    return out


def linreg_slope(values: np.ndarray, period: int) -> np.ndarray:
    """Steigung der Regressionsgerade ueber die letzten ``period`` Bars.

    Einheit: Wert je Bar. Die x-Achse ist 0..period-1, der Mittelwert also
    fest; damit laesst sich der Nenner vorab berechnen und die Formel ist in
    MQL5 in einer Schleife nachzubilden:

        slope = sum((x_i - x_bar) * (y_i - y_bar)) / sum((x_i - x_bar)^2)

    Der Nenner ist fuer festes ``period`` konstant.
    """
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if period < 2:
        return out
    x = np.arange(period, dtype=np.float64)
    x_bar = x.mean()
    dx = x - x_bar
    nenner = float((dx * dx).sum())
    if nenner <= 0.0:
        return out
    for i in range(period - 1, n):
        y = values[i - period + 1:i + 1]
        if np.isnan(y).any():
            continue
        out[i] = float((dx * (y - y.mean())).sum() / nenner)
    return out


def realized_vol(log_returns: np.ndarray, period: int) -> np.ndarray:
    """Standardabweichung der Log-Returns ueber ``period`` Bars (ddof=0).

    ddof=0 wie bei :func:`rolling_std_population`, damit MQL5 dieselbe Zahl
    liefert.
    """
    return rolling_std_population(log_returns, period)
