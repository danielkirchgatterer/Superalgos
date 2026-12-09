"""Kennzahlen, TF-korrekt annualisiert.

Alle Annualisierungen verwenden ``bars_per_year`` des jeweiligen Timeframes
(``Timeframe.bars_per_year``). Dasselbe Ergebnis auf M5 und auf D1 ergibt
damit vergleichbare Zahlen; eine feste Konstante wie 252 oder 365 waere auf
Intraday-Timeframes um Groessenordnungen falsch.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Metrics:
    """Ergebnis einer Auswertung."""

    n_bars: int
    n_steps: int
    net_return: float            # Gesamtrendite auf das Startkapital
    cagr: float                  # geometrisch annualisiert
    sharpe: float                # annualisiert
    sortino: float               # annualisiert
    volatility: float            # annualisiert
    max_drawdown: float          # positiv, in [0, 1]
    calmar: float
    profit_factor: float
    n_trades: int
    win_rate: float
    avg_holding_bars: float
    avg_holding_hours: float
    total_costs: float
    total_swap: float
    cost_share_of_gross: float   # Kosten relativ zum Brutto-P&L
    exposure: float              # Anteil der Bars mit offener Position
    final_equity: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)

    def summary_line(self, label: str = "") -> str:
        return (
            f"{label:<22s} Rendite {self.net_return*100:>8.2f} %  "
            f"CAGR {self.cagr*100:>7.2f} %  Sharpe {self.sharpe:>6.2f}  "
            f"Sortino {self.sortino:>6.2f}  MaxDD {self.max_drawdown*100:>6.2f} %  "
            f"PF {self.profit_factor:>5.2f}  Trades {self.n_trades:>5d}  "
            f"Win {self.win_rate*100:>5.1f} %  Haltedauer {self.avg_holding_bars:>6.1f} Bars"
        )


def _annualized_sharpe(returns: np.ndarray, bars_per_year: float, rf_per_bar: float) -> float:
    if returns.size < 2:
        return 0.0
    excess = returns - rf_per_bar
    sd = float(np.std(excess, ddof=1))
    if sd <= 0.0 or not math.isfinite(sd):
        return 0.0
    return float(np.mean(excess) / sd * math.sqrt(bars_per_year))


def _annualized_sortino(returns: np.ndarray, bars_per_year: float, rf_per_bar: float) -> float:
    if returns.size < 2:
        return 0.0
    excess = returns - rf_per_bar
    downside = np.minimum(excess, 0.0)
    # Nenner ueber ALLE Beobachtungen, nicht nur die negativen: sonst steigt
    # die Kennzahl, je seltener Verluste auftreten, unabhaengig von deren Hoehe.
    dd = float(np.sqrt(np.mean(downside ** 2)))
    if dd <= 0.0 or not math.isfinite(dd):
        return 0.0
    return float(np.mean(excess) / dd * math.sqrt(bars_per_year))


def max_drawdown(equity: np.ndarray) -> float:
    """Maximaler relativer Rueckgang vom laufenden Hoch, positiv."""
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0.0, 1.0 - equity / peak, 0.0)
    return float(np.nanmax(dd)) if dd.size else 0.0


def compute_metrics(
    equity: np.ndarray | list[float],
    *,
    bars_per_year: float,
    minutes_per_bar: int,
    trades: list | None = None,
    positions: np.ndarray | list[float] | None = None,
    total_costs: float = 0.0,
    total_swap: float = 0.0,
    gross_pnl: float | None = None,
    rf_rate: float = 0.0,
) -> Metrics:
    """Kennzahlen aus einer Equity-Kurve und einer Trade-Liste.

    ``equity`` enthaelt den Kontostand nach jedem Schritt, beginnend mit dem
    Startkapital; es hat damit ``n_steps + 1`` Elemente.
    """
    eq = np.asarray(equity, dtype=np.float64)
    if eq.size < 2:
        return Metrics(
            n_bars=int(eq.size), n_steps=0, net_return=0.0, cagr=0.0, sharpe=0.0,
            sortino=0.0, volatility=0.0, max_drawdown=0.0, calmar=0.0,
            profit_factor=0.0, n_trades=0, win_rate=0.0, avg_holding_bars=0.0,
            avg_holding_hours=0.0, total_costs=total_costs, total_swap=total_swap,
            cost_share_of_gross=0.0, exposure=0.0,
            final_equity=float(eq[-1]) if eq.size else 0.0,
        )

    start, final = float(eq[0]), float(eq[-1])
    n_steps = int(eq.size - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.diff(eq) / np.where(eq[:-1] != 0.0, eq[:-1], np.nan)
    returns = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)

    net_return = (final / start - 1.0) if start != 0.0 else 0.0
    years = n_steps / bars_per_year if bars_per_year > 0 else 0.0
    if final <= 0.0 and start > 0.0:
        cagr = -1.0          # Totalverlust: Stop-Out, kein undefinierter Wert
    elif years > 0 and start > 0:
        cagr = (final / start) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    rf_per_bar = rf_rate / bars_per_year if bars_per_year > 0 else 0.0
    sharpe = _annualized_sharpe(returns, bars_per_year, rf_per_bar)
    sortino = _annualized_sortino(returns, bars_per_year, rf_per_bar)
    vol = float(np.std(returns, ddof=1) * math.sqrt(bars_per_year)) if returns.size > 1 else 0.0
    mdd = max_drawdown(eq)
    calmar = (cagr / mdd) if mdd > 1e-12 else 0.0

    trades = trades or []
    wins = [t.pnl_net for t in trades if t.pnl_net > 0.0]
    losses = [t.pnl_net for t in trades if t.pnl_net < 0.0]
    gross_win, gross_loss = float(sum(wins)), float(abs(sum(losses)))
    if gross_loss > 0.0:
        profit_factor = gross_win / gross_loss
    else:
        profit_factor = float("inf") if gross_win > 0.0 else 0.0
    win_rate = len(wins) / len(trades) if trades else 0.0
    avg_bars = float(np.mean([t.bars_held for t in trades])) if trades else 0.0

    if positions is not None:
        pos = np.asarray(positions, dtype=np.float64)
        exposure = float(np.mean(pos != 0.0)) if pos.size else 0.0
    else:
        exposure = 0.0

    gross = gross_pnl if gross_pnl is not None else (final - start + total_costs + total_swap)
    cost_share = (total_costs + total_swap) / abs(gross) if abs(gross) > 1e-12 else 0.0

    return Metrics(
        n_bars=int(eq.size), n_steps=n_steps, net_return=net_return, cagr=cagr,
        sharpe=sharpe, sortino=sortino, volatility=vol, max_drawdown=mdd, calmar=calmar,
        profit_factor=profit_factor, n_trades=len(trades), win_rate=win_rate,
        avg_holding_bars=avg_bars, avg_holding_hours=avg_bars * minutes_per_bar / 60.0,
        total_costs=float(total_costs), total_swap=float(total_swap),
        cost_share_of_gross=float(cost_share), exposure=exposure, final_equity=final,
    )


def metrics_from_record(record, *, bars_per_year: float, minutes_per_bar: int,
                        rf_rate: float = 0.0) -> Metrics:
    """Kennzahlen direkt aus einem :class:`~rlmt5.env.EpisodeRecord`."""
    return compute_metrics(
        record.equity, bars_per_year=bars_per_year, minutes_per_bar=minutes_per_bar,
        trades=record.trades, positions=record.positions,
        total_costs=record.costs, total_swap=record.swap, rf_rate=rf_rate,
    )
