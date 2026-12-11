#!/usr/bin/env python3
"""Rollierender Walk-Forward mit Benchmarks je Fold.

    python scripts/05_walkforward.py --timeframe H1 --reward penalized
    python scripts/05_walkforward.py --timeframe H1 --reward pnl diff_sharpe penalized \
        --steps 150000 --seeds 42 1337 --max-folds 6

Je Fold wird trainiert, auf dem Validierungsfenster das Modell gewaehlt und
auf dem Testfenster genau einmal gemessen. Der gesperrte OOS-Block bleibt
ausgeschlossen.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.features import feature_set_override
from rlmt5.experiment_log import ExperimentEntry, ExperimentLog, overfitting_warning
from rlmt5.splits import development_range, final_oos_range, walk_forward_folds
from rlmt5.walkforward import run_walk_forward


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", default=None)
    ap.add_argument("--reward", nargs="*", default=None,
                    choices=["pnl", "diff_sharpe", "penalized"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--features", choices=["v1", "v2", "beide"], default="v1",
                    help="Merkmalssatz. beide = alle zwanzig; v2 = nur der "
                         "zweite Satz (Ablation). Der Export verlangt, dass "
                         "MQL5 jedes aktive Feature kennt.")
    ap.add_argument("--steps", type=int, default=None,
                    help="Schritte je Fold und Seed (Standard: training.total_timesteps)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--min-holding", default=None,
                    help="env.limits.min_holding, z. B. 48h. Bremst das "
                         "Umschalten und damit die Kosten; die ueberwachte "
                         "Messlatte verbessert sich damit deutlich.")
    ap.add_argument("--tag", default=None,
                    help="Suffix fuer das Modellverzeichnis, damit Laeufe mit "
                         "verschiedener Bremse sich nicht ueberschreiben.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("walkforward")

    base = Config.load(args.config)
    overrides = {}
    if args.timeframe:
        overrides["timeframe"] = args.timeframe
    if args.profile:
        overrides["costs"] = {"profile": args.profile}
    if args.min_holding is not None:
        overrides["env"] = {"limits": {"min_holding": args.min_holding}}
    satz = feature_set_override(args.features)
    if satz:
        overrides["features"] = satz
    if overrides:
        base = base.with_overrides(overrides)

    data_dir = ROOT / base.data.cache_dir
    path = parquet_path(data_dir, base.data.symbol, base.timeframe, base.data.source)
    if not path.exists():
        log.error("%s fehlt - zuerst scripts/01_fetch_data.py ausfuehren.", path.name)
        return 1
    df = load_parquet(path)
    quality = data_dir / f"quality_{base.data.source}_{base.data.symbol}_{base.timeframe}.json"

    n = len(df)
    dev = development_range(n, base)
    oos = final_oos_range(n, base)
    folds = walk_forward_folds(n, base)
    if args.max_folds:
        folds = folds[:args.max_folds]
    res = base.resolved

    print("=" * 112)
    print(f"Walk-Forward  {base.timeframe}  Profil {base.costs.profile}")
    print(f"Historie       {n:,} Bars  {df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}")
    print(f"Entwicklung    [{dev.start:,}, {dev.end:,})  "
          f"{df.index[dev.start]:%Y-%m-%d} .. {df.index[dev.end-1]:%Y-%m-%d}")
    if oos:
        print(f"OOS (gesperrt) [{oos.start:,}, {oos.end:,})  "
              f"{df.index[oos.start]:%Y-%m-%d} .. {df.index[oos.end-1]:%Y-%m-%d}   "
              f"locked={base.walkforward.final_oos.locked}")
    print(f"Fenster        Train {res.walkforward.train_window:,}  "
          f"Val {res.walkforward.val_window:,}  Test {res.walkforward.test_window:,}  "
          f"Schritt {res.walkforward.step:,}  Purge {res.walkforward.purge:,} Bars")
    print(f"Folds          {len(folds)}"
          + (f" (auf {args.max_folds} begrenzt)" if args.max_folds else ""))
    print("=" * 112)

    seeds = args.seeds or base.run.seeds
    steps = args.steps or base.training.total_timesteps
    kinds = args.reward or [base.reward.kind]
    print(f"Je Fold {len(seeds)} Seeds x {steps:,} Schritte, "
          f"{len(kinds)} Reward-Variante(n) -> "
          f"{len(folds) * len(seeds) * len(kinds)} Trainingslaeufe\n")

    exp_log = ExperimentLog(ROOT / base.run.artifacts_dir / "experiments.jsonl")
    reports = []
    for kind in kinds:
        cfg = base.with_overrides({"reward": {"kind": kind}})
        print("#" * 112)
        print(f"# Reward {kind}   Fingerprint {cfg.fingerprint()}")
        print("#" * 112)
        rep = run_walk_forward(
            df, cfg, seeds=seeds,
            out_dir=(ROOT / cfg.run.artifacts_dir / "models" / "walkforward"
                     / (f"{kind}_{args.tag}" if args.tag else kind)),
            quality_report=quality, total_timesteps=steps,
            max_folds=args.max_folds,
        )
        out = rep.to_json(ROOT / cfg.run.artifacts_dir / "reports"
                          / (f"walkforward_{cfg.timeframe}_{kind}"
                             + (f"_{args.tag}" if args.tag else "") + ".json"))
        print()
        print(rep.table())
        print()
        print("Urteil:")
        print(rep.verdict())
        print(f"\nBericht: {out}")
        print()
        reports.append((kind, rep))

        for fr in rep.folds:
            e = ExperimentEntry.from_config(
                cfg, kind="walkforward", seed=fr.best_seed,
                n_observations=fr.test_bars,
                note=f"Fold {fr.number} Test {fr.test_start[:10]}..{fr.test_end[:10]}",
            )
            e.sharpe = fr.agent.get("sharpe")
            e.net_return = fr.agent.get("net_return")
            e.max_drawdown = fr.agent.get("max_drawdown")
            e.n_trades = fr.agent.get("n_trades")
            e.variant = (f"wf|{cfg.fingerprint()}|{cfg.timeframe}|auswahl"
                         f"|{cfg.reward.kind}|{args.features}")
            exp_log.append(e)

            # Das Ensemble ist eine ZWEITE Messung auf demselben
            # Testfenster. Sie gehoert ins Protokoll, sonst zaehlt der
            # Overfitting-Bericht sie nicht und die Latte faellt zu tief
            # aus -- derselbe Fehler, der zweimal schon aufgetreten ist.
            if fr.agent_ensemble:
                ee = ExperimentEntry.from_config(
                    cfg, kind="walkforward", seed=None,
                    n_observations=fr.test_bars,
                    note=(f"Fold {fr.number} Test "
                          f"{fr.test_start[:10]}..{fr.test_end[:10]} "
                          f"Ensemble {fr.ensemble_mode} k={fr.ensemble_n_models}"),
                )
                ee.sharpe = fr.agent_ensemble.get("sharpe")
                ee.net_return = fr.agent_ensemble.get("net_return")
                ee.max_drawdown = fr.agent_ensemble.get("max_drawdown")
                ee.n_trades = fr.agent_ensemble.get("n_trades")
                ee.variant = (f"wf|{cfg.fingerprint()}|{cfg.timeframe}"
                              f"|ensemble_{fr.ensemble_mode}_k{fr.ensemble_n_models}"
                              f"|{cfg.reward.kind}|{args.features}")
                exp_log.append(ee)

    if len(reports) > 1:
        print("=" * 112)
        print("Vergleich der Reward-Varianten (Median ueber alle Folds):")
        print(f"{'Reward':<14}{'Sharpe':>9}{'Streuung':>10}{'Rendite':>10}"
              f"{'positiv':>9}{'> B&H':>8}{'> Zufall':>10}")
        for kind, rep in reports:
            s = rep.summary()
            print(f"{kind:<14}{s['agent_sharpe_median']:>+9.2f}"
                  f"{s['agent_sharpe_std']:>+10.2f}"
                  f"{s['agent_return_median']*100:>+9.2f} %"
                  f"{s['folds_positive']:>6}/{s['n_folds']:<2}"
                  f"{s['folds_beating_buy_hold']:>5}/{s['n_folds']:<2}"
                  f"{s['folds_beating_random_p95']:>7}/{s['n_folds']:<2}")
        print()

    # Die Multiple-Testing-Korrektur bezieht sich auf das beste Fold-Median
    # ueber alle Reward-Varianten, nicht auf den besten Einzelfold. Ein
    # einzelner Fold ist bei diesen Standardfehlern bedeutungslos.
    best_median = max(
        (rep.summary()["agent_sharpe_median"] for _, rep in reports),
        default=float("nan"),
    )
    test_bars = res.walkforward.test_window
    print("=" * 112)
    print(overfitting_warning(
        exp_log,
        best_sharpe_annualized=best_median,
        bars_per_year=res.bars_per_year,
        n_observations=test_bars * max(1, len(folds)),
        kind="walkforward",
    ))
    print("=" * 112)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
