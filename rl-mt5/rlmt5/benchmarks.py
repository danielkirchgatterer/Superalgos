"""Vergleichsmassstaebe.

Ein Agent ist nur dann etwas wert, wenn er diese schlaegt - nach Kosten.

``buy_and_hold``
    Einmal long zum ersten Open, halten bis zum letzten Close. Wird in zwei
    Varianten gerechnet: mit vollen CFD-Kosten (inklusive Swap ueber die
    gesamte Haltedauer) und ohne Kosten als reine Preisreferenz. Der
    Unterschied ist bei einem Krypto-CFD erheblich: 10 % Swap pro Jahr auf
    eine Long-Position summiert sich ueber Jahre zu einem Vielfachen der
    Transaktionskosten.

``random_policy``
    Zufaellige Aktionen, ueber mehrere Seeds. Liefert die Verteilung, gegen
    die ein Agent sich abgrenzen muss. Ein einzelner Zufallslauf ist
    bedeutungslos; erst die Streuung zeigt, ob ein Agentenergebnis
    ausserhalb des Rauschens liegt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .config import Config, CostProfile
from .costs import CostModel
from .dataset import EnvDataset
from .env import EpisodeRecord, TradingEnv
from .metrics import Metrics, compute_metrics, metrics_from_record

Policy = Callable[[np.ndarray], int]


def run_policy(env: TradingEnv, policy: Policy, *, max_episodes: int | None = None) -> list[EpisodeRecord]:
    """Eine Policy durch alle Segmente des Environments laufen lassen."""
    records: list[EpisodeRecord] = []
    episodes = max_episodes if max_episodes is not None else env.n_segments
    for _ in range(episodes):
        obs, _ = env.reset()
        while True:
            action = int(policy(obs))
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                records.append(info.get("episode_record", env.record))
                break
    return records


def merge_records(records: Sequence[EpisodeRecord], initial_equity: float) -> EpisodeRecord:
    """Mehrere Episoden zu einer durchgehenden Equity-Kurve verketten.

    Die P&L-Reihen werden aneinandergehaengt und die Equity daraus neu
    aufgebaut. Damit beziehen sich Drawdown und Sharpe auf den gesamten
    Testzeitraum, nicht auf einzelne Segmente.
    """
    merged = EpisodeRecord(
        start_index=records[0].start_index if records else 0,
        end_index=records[-1].end_index if records else 0,
    )
    equity = initial_equity
    merged.equity.append(equity)
    for rec in records:
        for pnl in rec.pnl_net:
            equity += pnl
            merged.pnl_net.append(pnl)
            merged.equity.append(equity)
        merged.positions.extend(rec.positions)
        merged.trades.extend(rec.trades)
        merged.costs += rec.costs
        merged.swap += rec.swap
        merged.terminated_by_drawdown |= rec.terminated_by_drawdown
        merged.stopped_out |= rec.stopped_out
    return merged


@dataclass(frozen=True)
class RandomPolicyResult:
    metrics: tuple[Metrics, ...]

    def _values(self, field: str) -> np.ndarray:
        return np.array([getattr(m, field) for m in self.metrics], dtype=np.float64)

    def mean(self, field: str) -> float:
        return float(np.mean(self._values(field)))

    def std(self, field: str) -> float:
        return float(np.std(self._values(field), ddof=1)) if len(self.metrics) > 1 else 0.0

    def quantile(self, field: str, q: float) -> float:
        return float(np.quantile(self._values(field), q))

    def percentile_of(self, field: str, value: float) -> float:
        """Anteil der Zufallslaeufe, die schlechter sind als ``value``."""
        values = self._values(field)
        return float(np.mean(values < value))

    def summary_line(self, field: str = "sharpe") -> str:
        return (
            f"Random-Policy ({len(self.metrics)} Seeds)  {field}: "
            f"Mittel {self.mean(field):+.3f}  Std {self.std(field):.3f}  "
            f"5 % {self.quantile(field, 0.05):+.3f}  95 % {self.quantile(field, 0.95):+.3f}"
        )


#: Benchmarks laufen ohne Risikomanagement-Eingriffe: kein Haltedauer-Limit,
#: kein Drawdown-Stopp, kein Wochenend-Flat. Sonst endet der Vergleichslauf
#: vorzeitig und deckt einen kuerzeren Zeitraum ab als der Agent, womit CAGR
#: und Sharpe nicht mehr vergleichbar sind. Ob der Drawdown-Stopp beim
#: AGENTEN greift, wird separat berichtet.
BENCHMARK_OVERRIDES = {
    "env": {"limits": {"max_holding": "100y", "max_drawdown_stop": 0.999,
                       "force_flat_before_weekend": False}},
}


def random_policy(dataset: EnvDataset, cfg: Config, *, seeds: int | None = None,
                  mode: str = "eval") -> RandomPolicyResult:
    n_seeds = seeds if seeds is not None else cfg.evaluation.benchmarks.random_seeds
    res = cfg.resolved
    bench_cfg = cfg.with_overrides(BENCHMARK_OVERRIDES)
    out: list[Metrics] = []
    for seed in range(n_seeds):
        env = TradingEnv(dataset, bench_cfg, mode=mode)       # type: ignore[arg-type]
        rng = np.random.default_rng(seed)
        records: list[EpisodeRecord] = []
        for _ in range(env.n_segments):
            env.reset(seed=seed)
            while True:
                _, _, term, trunc, info = env.step(int(rng.integers(0, 3)))
                if term or trunc:
                    records.append(info.get("episode_record", env.record))
                    break
        merged = merge_records(records, cfg.env.initial_equity)
        out.append(metrics_from_record(
            merged, bars_per_year=res.bars_per_year,
            minutes_per_bar=res.timeframe.minutes, rf_rate=cfg.evaluation.metrics_rf_rate,
        ))
    return RandomPolicyResult(tuple(out))


def zero_cost_profile(reference: "CostProfile") -> "CostProfile":
    """Kopie eines Kostenprofils mit allen Kosten auf null.

    Behaelt Contract Size und Lot-Grenzen, damit die Positionsgroesse
    identisch bleibt und nur die Kosten wegfallen.
    """
    data = reference.model_dump()
    data["spread"] = {"mode": "fixed_usd", "typical_usd": 0.0, "min_usd": 0.0,
                      "stress_multiplier": 1.0, "stress_return_atr": 1e18}
    data["commission"] = {"mode": "none", "usd_per_lot_per_side": 0.0, "pct_per_side": 0.0}
    data["slippage"] = {"mode": "none", "usd_per_side": 0.0}
    data["swap"] = {"mode": "none"}
    data["name"] = f"{reference.name}_zero_cost"
    return type(reference).model_validate(data)


def constant_policy(dataset: EnvDataset, cfg: Config, action: int, *,
                    with_costs: bool = True) -> Metrics:
    """Dieselbe Aktion auf jedem Bar: 0 short, 1 flat, 2 long.

    ``buy_and_hold`` ist der Sonderfall ``action=2``. Gebraucht werden die
    anderen zwei, weil "schlaegt der Agent Buy-and-Hold" in einem fallenden
    Markt die falsche Frage ist: dort verliert Buy-and-Hold, und ein Agent,
    der etwas weniger verliert, sieht gut aus, obwohl Flat besser war und
    Short das Richtige gewesen waere. Genau dieser Fall trat auf dem
    gesperrten Block ein (docs/RESULTS.md).

    Risikogrenzen sind wie bei allen Benchmarks abgeschaltet, sonst deckt der
    Vergleichslauf einen kuerzeren Zeitraum ab als der Agent.
    """
    if action not in (0, 1, 2):
        raise ValueError(f"action muss 0, 1 oder 2 sein, nicht {action!r}")
    res = cfg.resolved
    bench_cfg = cfg.with_overrides(BENCHMARK_OVERRIDES)
    env = TradingEnv(dataset, bench_cfg, mode="eval")
    if not with_costs:
        env.costs = CostModel(zero_cost_profile(bench_cfg.cost_profile))

    records: list[EpisodeRecord] = []
    for _ in range(env.n_segments):
        env.reset()
        while True:
            _, _, term, trunc, info = env.step(int(action))
            if term or trunc:
                records.append(info.get("episode_record", env.record))
                break
    merged = merge_records(records, cfg.env.initial_equity)
    return metrics_from_record(
        merged, bars_per_year=res.bars_per_year,
        minutes_per_bar=res.timeframe.minutes, rf_rate=cfg.evaluation.metrics_rf_rate,
    )


def signal_policy(dataset: EnvDataset, cfg: Config, actions: np.ndarray, *,
                  with_costs: bool = True) -> Metrics:
    """Eine je Bar vorgegebene Aktionsfolge, mit denselben Kosten wie der Agent.

    ``actions`` ist ein Array der Laenge ``dataset.n_bars`` mit 0 short,
    1 flat, 2 long. Die Aktion fuer Bar ``i`` wird aus Informationen bis zum
    Schluss von Bar ``i`` gebildet; ausgefuehrt wird wie immer zum Open von
    Bar ``i+1``. Das Environment uebernimmt das, hier wird nur gelesen.

    Gedacht fuer regelbasierte Politiken, die nichts lernen: dort gibt es
    nichts zu ueberfitten, und das Ergebnis ist deterministisch.

    Risikogrenzen sind wie bei allen Benchmarks abgeschaltet, sonst deckt der
    Vergleichslauf einen kuerzeren Zeitraum ab als Buy-and-Hold.
    """
    actions = np.asarray(actions)
    if actions.shape != (dataset.n_bars,):
        raise ValueError(f"actions muss die Form ({dataset.n_bars},) haben, "
                         f"nicht {actions.shape}")
    if not np.isin(actions, (0, 1, 2)).all():
        raise ValueError("actions darf nur 0, 1 oder 2 enthalten")
    res = cfg.resolved
    bench_cfg = cfg.with_overrides(BENCHMARK_OVERRIDES)
    env = TradingEnv(dataset, bench_cfg, mode="eval")
    if not with_costs:
        env.costs = CostModel(zero_cost_profile(bench_cfg.cost_profile))

    records: list[EpisodeRecord] = []
    for _ in range(env.n_segments):
        env.reset()
        while True:
            a = int(actions[env.i])
            _, _, term, trunc, info = env.step(a)
            if term or trunc:
                records.append(info.get("episode_record", env.record))
                break
    merged = merge_records(records, cfg.env.initial_equity)
    return metrics_from_record(
        merged, bars_per_year=res.bars_per_year,
        minutes_per_bar=res.timeframe.minutes, rf_rate=cfg.evaluation.metrics_rf_rate,
    )


def buy_and_hold(dataset: EnvDataset, cfg: Config, *, with_costs: bool = True) -> Metrics:
    """Long vom ersten handelbaren Bar bis zum Ende, ueber alle Segmente.

    Mit ``with_costs=False`` wird die reine Preisentwicklung gerechnet: keine
    Spreads, keine Kommission, kein Swap. Das ist die Referenz, die ein
    Spot-Halter erreicht; mit ``with_costs=True`` die, die ein CFD-Halter
    tatsaechlich bekommt. Bei einem Krypto-CFD mit 10 % Swap pro Jahr liegen
    zwischen beiden Zahlen ueber mehrere Jahre Groessenordnungen.

    Das Haltedauer-Limit und der Drawdown-Stopp werden ausgeschaltet: ein
    Buy-and-Hold-Vergleich, der nach 14 Tagen zwangsweise flach geht, ist
    kein Buy-and-Hold.
    """
    res = cfg.resolved
    bh_cfg = cfg.with_overrides(BENCHMARK_OVERRIDES)
    env = TradingEnv(dataset, bh_cfg, mode="eval")
    if not with_costs:
        env.costs = CostModel(zero_cost_profile(bh_cfg.cost_profile))

    records: list[EpisodeRecord] = []
    for _ in range(env.n_segments):
        env.reset()
        while True:
            _, _, term, trunc, info = env.step(2)       # 2 = Long
            if term or trunc:
                records.append(info.get("episode_record", env.record))
                break
    merged = merge_records(records, cfg.env.initial_equity)
    return metrics_from_record(
        merged, bars_per_year=res.bars_per_year,
        minutes_per_bar=res.timeframe.minutes, rf_rate=cfg.evaluation.metrics_rf_rate,
    )


def price_return(dataset: EnvDataset) -> float:
    """Reine Preisveraenderung des Datasets, ohne jede Kostenannahme."""
    first = float(dataset.open_[0])
    last = float(dataset.close[-1])
    return last / first - 1.0 if first > 0 else 0.0
