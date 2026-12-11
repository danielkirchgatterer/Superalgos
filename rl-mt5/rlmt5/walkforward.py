"""Rollierender Walk-Forward.

Je Fold wird auf dem Trainingsfenster trainiert, auf dem Validierungsfenster
das Modell ausgewaehlt und auf dem danach liegenden Testfenster genau einmal
gemessen. Dann rollen alle drei Fenster um ``walkforward.step`` Bars weiter.

Drei Punkte, auf die es dabei ankommt:

1. **Der Scaler wird je Fold neu und nur auf dem Trainingsfenster gefittet.**
   Ein global gefitteter Scaler traegt Lage und Streuung der spaeteren Jahre
   in die frueheren Folds hinein. Das ist die subtilste Form von Leakage in
   dieser Pipeline, weil sie nirgends auffaellt: die Kennzahlen sehen nur
   besser aus.

2. **Das Testfenster wird je Fold genau einmal angefasst.** Es geht nicht in
   Early Stopping ein und nicht in die Auswahl zwischen Seeds. Wird derselbe
   Fold mehrfach mit verschiedenen Einstellungen gefahren, ist das Ergebnis
   kein Out-of-Sample-Ergebnis mehr -- der Variantenzaehler in
   :mod:`rlmt5.experiment_log` haelt das fest.

3. **Gemessen wird die Verteilung, nicht der beste Fold.** Ein einzelner
   guter Fold sagt bei den hier vorliegenden Standardfehlern nichts aus
   (siehe ``docs/OVERFITTING.md``). Darum berichtet der Report Median,
   Streuung und den Anteil positiver Folds, und stellt jeden Fold neben
   Buy-and-Hold und die Zufallsverteilung desselben Fensters.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmarks import buy_and_hold, random_policy
from .config import Config
from .dataset import build_dataset, segments_from_report
from .features import FeatureScaler, compute_features
from .metrics import Metrics
from .splits import Fold, walk_forward_folds
from .train import evaluate_model, train

log = logging.getLogger(__name__)


@dataclass
class FoldResult:
    """Ergebnis eines Folds: Agent, Benchmarks und die Fensterlage."""

    number: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_bars: int
    test_bars: int

    agent: dict = field(default_factory=dict)
    buy_hold: dict = field(default_factory=dict)
    buy_hold_gross: dict = field(default_factory=dict)
    random_mean_sharpe: float = float("nan")
    random_p95_sharpe: float = float("nan")
    random_mean_return: float = float("nan")
    random_p95_return: float = float("nan")

    seeds: list[int] = field(default_factory=list)
    per_seed: list[dict] = field(default_factory=list)
    best_seed: int | None = None
    selection_metric: str = ""

    # Ensemble ueber ALLE Seeds, ohne Auswahl nach Validierung.
    # Grund: innerhalb einer Konfiguration korreliert Validierungs- mit
    # Test-Sharpe nur mit r = +0,255 (6,5 % erklaerte Varianz, n=294),
    # die Seed-Auswahl ist also weitgehend eine Lotterie. Siehe
    # rlmt5/ensemble.py und docs/RESULTS.md.
    agent_ensemble: dict = field(default_factory=dict)
    ensemble_mode: str = ""
    ensemble_n_models: int = 0

    @property
    def ensemble_sharpe(self) -> float:
        return float(self.agent_ensemble.get("sharpe", float("nan")))

    @property
    def agent_sharpe(self) -> float:
        return float(self.agent.get("sharpe", float("nan")))

    @property
    def agent_return(self) -> float:
        return float(self.agent.get("net_return", float("nan")))

    @property
    def beats_buy_hold(self) -> bool:
        return self.agent_sharpe > float(self.buy_hold.get("sharpe", float("inf")))

    @property
    def beats_random_p95(self) -> bool:
        return self.agent_sharpe > self.random_p95_sharpe


@dataclass
class WalkForwardReport:
    timeframe: str
    reward_kind: str
    cost_profile: str
    fingerprint: str
    n_folds: int
    folds: list[FoldResult] = field(default_factory=list)

    # Das Rechenbudget je Fold und Seed, nicht der Zeitpunkt, an dem das
    # beste Modell lag. Early Stopping greift unterschiedlich frueh; wer
    # ``best_timesteps`` als Budget liest, haelt gleiche Laeufe fuer
    # ungleiche. Ohne diese Angabe ist ein Vergleich zwischen Timeframes
    # nicht pruefbar.
    total_timesteps: int = 0
    seeds: list[int] = field(default_factory=list)

    def _series(self, attr: str) -> np.ndarray:
        return np.array([getattr(f, attr) for f in self.folds], dtype=np.float64)

    def summary(self) -> dict:
        ag_s = self._series("agent_sharpe")
        ag_r = self._series("agent_return")
        bh_s = np.array([f.buy_hold.get("sharpe", np.nan) for f in self.folds])
        bh_r = np.array([f.buy_hold.get("net_return", np.nan) for f in self.folds])
        rnd95 = self._series("random_p95_sharpe")
        finite = np.isfinite(ag_s)
        return {
            "n_folds": len(self.folds),
            "agent_sharpe_median": float(np.nanmedian(ag_s)),
            "agent_sharpe_mean": float(np.nanmean(ag_s)),
            "agent_sharpe_std": float(np.nanstd(ag_s, ddof=1)) if finite.sum() > 1 else float("nan"),
            "agent_return_median": float(np.nanmedian(ag_r)),
            "agent_return_total": float(np.nansum(ag_r)),
            "buy_hold_sharpe_median": float(np.nanmedian(bh_s)),
            "buy_hold_return_median": float(np.nanmedian(bh_r)),
            "buy_hold_return_total": float(np.nansum(bh_r)),
            "folds_positive": int(np.nansum(ag_r > 0)),
            "folds_beating_buy_hold": int(np.nansum(ag_s > bh_s)),
            "folds_beating_random_p95": int(np.nansum(ag_s > rnd95)),
        }

    def to_json(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timeframe": self.timeframe, "reward_kind": self.reward_kind,
            "cost_profile": self.cost_profile, "fingerprint": self.fingerprint,
            "total_timesteps": self.total_timesteps, "seeds": list(self.seeds),
            "summary": self.summary(),
            "folds": [asdict(f) for f in self.folds],
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    def table(self) -> str:
        """Eine Zeile je Fold: Agent neben den Benchmarks desselben Fensters."""
        head = (
            f"{'Fold':>4}  {'Testfenster':<23}  {'Bars':>5}  "
            f"{'Agent Sh':>8}  {'Agent Ret':>9}  {'B&H Sh':>7}  {'B&H Ret':>8}  "
            f"{'Rnd 95% Sh':>10}  {'Trades':>6}  Urteil"
        )
        lines = [head, "-" * len(head)]
        for f in self.folds:
            verdict = []
            if f.beats_buy_hold:
                verdict.append("> B&H")
            if f.beats_random_p95:
                verdict.append("> Zufall")
            lines.append(
                f"{f.number:>4}  {f.test_start[:10]}..{f.test_end[:10]}  {f.test_bars:>5}  "
                f"{f.agent_sharpe:>+8.2f}  {f.agent_return*100:>+8.2f} %  "
                f"{f.buy_hold.get('sharpe', float('nan')):>+7.2f}  "
                f"{f.buy_hold.get('net_return', float('nan'))*100:>+7.2f} %  "
                f"{f.random_p95_sharpe:>+10.2f}  "
                f"{f.agent.get('n_trades', 0):>6}  {', '.join(verdict) or '-'}"
            )
        s = self.summary()
        lines.append("-" * len(head))
        lines.append(
            f"Median ueber {s['n_folds']} Folds:  Agent Sharpe {s['agent_sharpe_median']:+.2f} "
            f"(Streuung {s['agent_sharpe_std']:+.2f})   Rendite {s['agent_return_median']*100:+.2f} %"
            f"   |   Buy&Hold Sharpe {s['buy_hold_sharpe_median']:+.2f} "
            f"Rendite {s['buy_hold_return_median']*100:+.2f} %"
        )
        lines.append(
            f"Positive Folds: {s['folds_positive']}/{s['n_folds']}   "
            f"besser als Buy&Hold: {s['folds_beating_buy_hold']}/{s['n_folds']}   "
            f"besser als 95 %-Quantil des Zufalls: {s['folds_beating_random_p95']}/{s['n_folds']}"
        )
        return "\n".join(lines)

    def verdict(self) -> str:
        """Klartext, auch wenn er unangenehm ist."""
        s = self.summary()
        n = s["n_folds"]
        out = []
        if s["folds_beating_buy_hold"] <= n / 2:
            out.append(
                f"Der Agent schlaegt Buy-and-Hold nach Kosten in nur "
                f"{s['folds_beating_buy_hold']} von {n} Folds. Das ist kein Vorteil, "
                f"sondern innerhalb dessen, was Muenzwurf erzeugt."
            )
        else:
            out.append(
                f"Der Agent schlaegt Buy-and-Hold nach Kosten in "
                f"{s['folds_beating_buy_hold']} von {n} Folds."
            )
        if s["folds_beating_random_p95"] < n:
            out.append(
                f"In {n - s['folds_beating_random_p95']} von {n} Folds liegt der Agent "
                f"nicht ueber dem 95-%-Quantil der Zufallspolitik auf demselben Fenster. "
                f"Dort ist das Ergebnis nicht von Rauschen zu unterscheiden."
            )
        if not np.isfinite(s["agent_sharpe_std"]) or s["agent_sharpe_std"] > abs(
            s["agent_sharpe_median"]
        ):
            out.append(
                f"Die Streuung der Sharpe ueber die Folds ({s['agent_sharpe_std']:+.2f}) ist "
                f"groesser als ihr Median ({s['agent_sharpe_median']:+.2f}). Das Ergebnis "
                f"haengt staerker davon ab, welches Fenster gemessen wird, als von der Strategie."
            )
        return "\n".join(f"- {line}" for line in out)


def _metrics_dict(m: Metrics) -> dict:
    return {
        "sharpe": float(m.sharpe), "sortino": float(m.sortino),
        "net_return": float(m.net_return), "cagr": float(m.cagr),
        "max_drawdown": float(m.max_drawdown), "profit_factor": float(m.profit_factor),
        "n_trades": int(m.n_trades), "win_rate": float(m.win_rate),
        "avg_holding_bars": float(m.avg_holding_bars),
        "avg_holding_hours": float(m.avg_holding_hours),
        "exposure": float(m.exposure), "total_costs": float(m.total_costs),
        "total_swap": float(m.total_swap), "n_bars": int(m.n_bars),
        "final_equity": float(m.final_equity),
    }


def run_fold(
    fold: Fold,
    df: pd.DataFrame,
    cfg: Config,
    *,
    seeds: list[int],
    out_dir: Path,
    segments=None,
    total_timesteps: int | None = None,
    verbose: int = 1,
) -> FoldResult:
    """Einen Fold rechnen: Scaler, Training je Seed, Auswahl, einmal Test."""
    res = cfg.resolved

    # Scaler strikt auf dem Trainingsfenster dieses Folds.
    feats_train = compute_features(
        df.iloc[fold.train.start:fold.train.end], res.features, cfg.features.set
    )
    scaler = FeatureScaler.fit(
        feats_train, kind=cfg.features.scaler.kind,
        clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
    )
    full = build_dataset(df, cfg, scaler, segments=segments)
    train_ds = full.slice(fold.train.start, fold.train.end)
    val_ds = full.slice(fold.val.start, fold.val.end)
    test_ds = full.slice(fold.test.start, fold.test.end)

    metric = cfg.training.early_stopping.metric
    per_seed: list[dict] = []
    best = None
    for seed in seeds:
        if verbose:
            log.info("Fold %d, Seed %d: Training ...", fold.number, seed)
        tr = train(cfg, train_ds, val_ds, seed=seed,
                   out_dir=out_dir / f"fold{fold.number:02d}",
                   tag=f"wf{fold.number:02d}", total_timesteps=total_timesteps,
                   verbose=0)
        val_m = tr.final_val_metrics or {}
        per_seed.append({
            "seed": seed, "val_sharpe": val_m.get("sharpe"),
            "val_net_return": val_m.get("net_return"),
            "selection_value": tr.best_metric,
            "best_timesteps": tr.best_timesteps,
            "stopped_early": tr.stopped_early,
            "model_path": tr.model_path,
        })
        # Auswahl ausschliesslich nach dem Validierungsfenster.
        key = float(val_m.get(metric, float("-inf")) or float("-inf"))
        if best is None or key > best[0]:
            best = (key, seed, tr.model_path)

    assert best is not None, "keine Seeds trainiert"
    _, best_seed, model_path = best

    # Genau eine Messung auf dem Testfenster.
    from stable_baselines3 import PPO
    model = PPO.load(model_path, device="cpu")
    agent_m = evaluate_model(model, test_ds, cfg)

    # Zusaetzlich das Ensemble ueber ALLE Seeds, ohne Auswahl. Laeuft durch
    # denselben evaluate_model-Pfad, damit die Zahlen vergleichbar sind.
    # Bei einem einzigen Seed ist das Ensemble identisch mit dem Modell;
    # dann wird nicht doppelt gemessen.
    ens_m = None
    ens_mode = cfg.evaluation.ensemble_mode
    pfade = [d["model_path"] for d in per_seed if d.get("model_path")]
    if ens_mode and len(pfade) > 1:
        from .ensemble import load_ensemble
        ens = load_ensemble(pfade, mode=ens_mode)
        ens_m = evaluate_model(ens, test_ds, cfg)

    bh = buy_and_hold(test_ds, cfg, with_costs=True)
    bh_gross = buy_and_hold(test_ds, cfg, with_costs=False)
    rnd = random_policy(test_ds, cfg, seeds=cfg.evaluation.benchmarks.random_seeds)

    return FoldResult(
        number=fold.number,
        train_start=str(df.index[fold.train.start]),
        train_end=str(df.index[fold.train.end - 1]),
        test_start=str(df.index[fold.test.start]),
        test_end=str(df.index[fold.test.end - 1]),
        train_bars=fold.train.length,
        test_bars=fold.test.length,
        agent=_metrics_dict(agent_m),
        buy_hold=_metrics_dict(bh),
        buy_hold_gross=_metrics_dict(bh_gross),
        random_mean_sharpe=float(rnd.mean("sharpe")),
        random_p95_sharpe=float(rnd.quantile("sharpe", 0.95)),
        random_mean_return=float(rnd.mean("net_return")),
        random_p95_return=float(rnd.quantile("net_return", 0.95)),
        seeds=list(seeds),
        per_seed=per_seed,
        agent_ensemble=_metrics_dict(ens_m) if ens_m is not None else {},
        ensemble_mode=ens_mode if ens_m is not None else "",
        ensemble_n_models=len(pfade) if ens_m is not None else 0,
        best_seed=best_seed,
        selection_metric=metric,
    )


def run_walk_forward(
    df: pd.DataFrame,
    cfg: Config,
    *,
    seeds: list[int] | None = None,
    out_dir: Path | str = "artifacts/models/walkforward",
    quality_report: str | Path | None = None,
    total_timesteps: int | None = None,
    max_folds: int | None = None,
    verbose: int = 1,
) -> WalkForwardReport:
    """Alle Folds rechnen. Der gesperrte OOS-Block bleibt ausgeschlossen."""
    seeds = list(seeds or cfg.run.seeds)
    out_dir = Path(out_dir)
    segments = segments_from_report(str(quality_report)) if quality_report else None

    folds = walk_forward_folds(len(df), cfg)
    if max_folds is not None:
        folds = folds[:max_folds]

    report = WalkForwardReport(
        timeframe=cfg.timeframe, reward_kind=cfg.reward.kind,
        cost_profile=cfg.costs.profile, fingerprint=cfg.fingerprint(),
        n_folds=len(folds),
        total_timesteps=int(total_timesteps or cfg.training.total_timesteps),
        seeds=list(seeds),
    )
    for fold in folds:
        fr = run_fold(fold, df, cfg, seeds=seeds, out_dir=out_dir,
                      segments=segments, total_timesteps=total_timesteps,
                      verbose=verbose)
        report.folds.append(fr)
        if verbose:
            log.info(
                "Fold %d fertig: Agent Sharpe %+.2f (Rendite %+.2f %%)  "
                "Buy&Hold %+.2f (%+.2f %%)  Zufall 95%% %+.2f",
                fr.number, fr.agent_sharpe, fr.agent_return * 100,
                fr.buy_hold.get("sharpe", float("nan")),
                fr.buy_hold.get("net_return", float("nan")) * 100,
                fr.random_p95_sharpe,
            )
    report.n_folds = len(report.folds)
    return report
