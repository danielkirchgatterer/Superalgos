"""Reward-Varianten, per Config waehlbar.

Alle Varianten bauen auf dem Netto-P&L eines Schritts auf, also auf dem
Mark-to-Market-Ergebnis abzueglich Spread, Slippage, Kommission und Swap.

``pnl``
    Netto-P&L direkt. Das ehrlichste Signal und die Referenz: wenn ein Agent
    hier nicht funktioniert, liegt es nicht an der Reward-Formulierung.

``diff_sharpe``
    Differentielle Sharpe-Ratio nach Moody und Saffell. Belohnt
    risikoadjustierten Ertrag online, ohne auf das Episodenende zu warten.
    Ein Schritt mit gutem P&L bei hoher laufender Volatilitaet erhaelt
    weniger Reward als derselbe Schritt in ruhiger Phase.

``penalized``
    Netto-P&L mit Abzuegen fuer neuen Drawdown, Positionswechsel
    (Overtrading) und optional Haltedauer.

Normalisierung
--------------
``reward.normalize_by`` entscheidet, in welcher Einheit der P&L in den Reward
geht. ``atr`` ist der Default und wichtig: BTC bei 4.000 und bei 90.000
erzeugt fuer dieselbe Bewegung in ATR-Einheiten einen zehnfach anderen
USD-P&L. Ohne Normalisierung dominieren die Hochpreisjahre das Training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import RewardCfg


@dataclass
class StepOutcome:
    """Was in einem Environment-Schritt passiert ist."""

    pnl_gross: float          # Mark-to-Market vor Kosten, Konto-Waehrung
    costs: float              # Spread + Slippage + Kommission
    swap: float               # Haltekosten (positiv = Kosten)
    position_before: float    # Lots vor der Aktion
    position_after: float     # Lots nach der Aktion
    traded_lots: float        # gehandeltes Volumen, >= 0
    equity: float             # Equity nach diesem Schritt
    peak_equity: float        # bisheriges Equity-Hoch
    drawdown: float           # aktueller relativer Drawdown in [0, 1]
    drawdown_before: float    # Drawdown vor diesem Schritt
    atr: float                # ATR der abgerechneten Bar, Preiseinheit
    units: float              # gehandelte/gehaltene Basiseinheiten (lots * contract_size)

    @property
    def pnl_net(self) -> float:
        return self.pnl_gross - self.costs - self.swap


class RewardFunction:
    """Basisklasse. ``reset`` wird bei jedem Episodenstart aufgerufen."""

    def __init__(self, cfg: RewardCfg):
        self.cfg = cfg

    def reset(self) -> None:
        pass

    def normalize(self, outcome: StepOutcome) -> float:
        """P&L in die konfigurierte Einheit bringen."""
        mode = self.cfg.normalize_by
        pnl = outcome.pnl_net
        if mode == "none":
            return pnl
        if mode == "equity":
            base = outcome.equity if outcome.equity > 0.0 else 1.0
            return pnl / base
        if mode == "atr":
            # Nenner ist die ATR in Konto-Waehrung fuer die gehaltene Groesse.
            # Bei flacher Position gibt es nichts zu normalisieren, dann wird
            # die Referenzgroesse aus den gehandelten Einheiten gebildet.
            units = abs(outcome.units)
            base = outcome.atr * units
            if base <= 0.0 or not math.isfinite(base):
                return 0.0 if pnl == 0.0 else pnl / max(abs(pnl), 1.0)
            return pnl / base
        raise ValueError(f"reward.normalize_by={mode!r} unbekannt.")  # pragma: no cover

    def __call__(self, outcome: StepOutcome) -> float:
        raise NotImplementedError


class PnlReward(RewardFunction):
    def __call__(self, outcome: StepOutcome) -> float:
        return self.normalize(outcome) * self.cfg.scale


class DifferentialSharpeReward(RewardFunction):
    """Differentielle Sharpe-Ratio (Moody & Saffell, 1998).

    Rekursion mit Adaptionsrate ``eta``::

        dA = R_t - A_{t-1}
        dB = R_t^2 - B_{t-1}
        D_t = (B_{t-1} * dA - 0.5 * A_{t-1} * dB) / (B_{t-1} - A_{t-1}^2)^{3/2}
        A_t = A_{t-1} + eta * dA
        B_t = B_{t-1} + eta * dB

    ``A`` ist das laufende erste Moment der Returns, ``B`` das zweite. Der
    Nenner ist die laufende Varianz hoch 3/2. Solange zu wenige Beobachtungen
    vorliegen, ist die Varianz numerisch 0; in dieser Anlaufphase wird der
    rohe Return zurueckgegeben, damit der Agent nicht auf einem instabilen
    Quotienten lernt.
    """

    _EPS = 1e-8
    _WARMUP = 16

    def __init__(self, cfg: RewardCfg):
        super().__init__(cfg)
        self.eta = float(cfg.diff_sharpe.eta)
        self.reset()

    def reset(self) -> None:
        self.a = 0.0
        self.b = 0.0
        self.n = 0

    def __call__(self, outcome: StepOutcome) -> float:
        r = self.normalize(outcome)
        d_a = r - self.a
        d_b = r * r - self.b
        variance = self.b - self.a * self.a

        if self.n < self._WARMUP or variance <= self._EPS:
            reward = r
        else:
            denom = variance ** 1.5
            reward = (self.b * d_a - 0.5 * self.a * d_b) / denom
            if not math.isfinite(reward):
                reward = 0.0

        self.a += self.eta * d_a
        self.b += self.eta * d_b
        self.n += 1
        return reward * self.cfg.scale


class PenalizedPnlReward(RewardFunction):
    """Netto-P&L minus Strafen fuer Drawdown, Overtrading und Haltedauer."""

    def __init__(self, cfg: RewardCfg):
        super().__init__(cfg)
        p = cfg.penalized
        self.dd_w = float(p.drawdown_penalty)
        self.turn_w = float(p.turnover_penalty)
        self.hold_w = float(p.holding_penalty)

    def __call__(self, outcome: StepOutcome) -> float:
        reward = self.normalize(outcome)
        # Nur NEUER Drawdown wird bestraft; eine Erholung erzeugt keinen Bonus,
        # sonst liesse sich die Strafe durch Hin und Her neutralisieren.
        dd_increase = max(0.0, outcome.drawdown - outcome.drawdown_before)
        reward -= self.dd_w * dd_increase
        if self.turn_w:
            reward -= self.turn_w * abs(outcome.traded_lots)
        if self.hold_w:
            reward -= self.hold_w * (1.0 if outcome.position_after != 0.0 else 0.0)
        return reward * self.cfg.scale


_REGISTRY: dict[str, type[RewardFunction]] = {
    "pnl": PnlReward,
    "diff_sharpe": DifferentialSharpeReward,
    "penalized": PenalizedPnlReward,
}


def make_reward(cfg: RewardCfg) -> RewardFunction:
    try:
        return _REGISTRY[cfg.kind](cfg)
    except KeyError as exc:                                      # pragma: no cover
        raise ValueError(
            f"reward.kind={cfg.kind!r} unbekannt. Erlaubt: {sorted(_REGISTRY)}"
        ) from exc
