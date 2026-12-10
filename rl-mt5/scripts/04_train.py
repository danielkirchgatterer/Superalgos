#!/usr/bin/env python3
"""Ein PPO-Modell trainieren (Train/Val-Split, OOS bleibt gesperrt).

    python scripts/04_train.py --timeframe H1 --steps 200000 --seeds 42
    python scripts/04_train.py --timeframe H1 --reward diff_sharpe --seeds 42 1337
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5.benchmarks import buy_and_hold, random_policy
from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.experiment_log import ExperimentEntry, ExperimentLog, overfitting_warning
from rlmt5.features import FeatureScaler, compute_features, feature_set_override
from rlmt5.splits import development_range, final_oos_range, simple_train_val_split
from rlmt5.train import train


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", default=None)
    ap.add_argument("--reward", default=None, choices=["pnl", "diff_sharpe", "penalized"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--features", choices=["v1", "v2", "beide"], default="v1",
                    help="Merkmalssatz. beide = alle zwanzig; v2 = nur der "
                         "zweite Satz (Ablation). Der Export verlangt, dass "
                         "MQL5 jedes aktive Feature kennt.")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--val-fraction", type=float, default=None,
                    help="Anteil statt walkforward.val_window")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("train")

    overrides: dict = {}
    if args.timeframe:
        overrides["timeframe"] = args.timeframe
    if args.reward:
        overrides["reward"] = {"kind": args.reward}
    if args.profile:
        overrides["costs"] = {"profile": args.profile}
    satz = feature_set_override(args.features)
    if satz:
        overrides["features"] = satz
    cfg = Config.load(args.config)
    if overrides:
        cfg = cfg.with_overrides(overrides)
    res = cfg.resolved
    seeds = args.seeds or cfg.run.seeds

    data_dir = ROOT / cfg.data.cache_dir
    path = parquet_path(data_dir, cfg.data.symbol, cfg.timeframe, cfg.data.source)
    report = data_dir / f"quality_{cfg.data.source}_{cfg.data.symbol}_{cfg.timeframe}.json"
    if not path.exists():
        log.error("%s fehlt - zuerst scripts/01_fetch_data.py ausfuehren.", path.name)
        return 1
    df = load_parquet(path)
    segments = segments_from_report(str(report)) if report.exists() else None

    n = len(df)
    dev = development_range(n, cfg)
    oos = final_oos_range(n, cfg)
    train_rng, val_rng = simple_train_val_split(n, cfg, val_fraction=args.val_fraction)

    print("=" * 100)
    print(f"{cfg.timeframe}  Reward {cfg.reward.kind}  Profil {cfg.costs.profile}  "
          f"Fingerprint {cfg.fingerprint()}")
    print(f"Historie       {n:,} Bars  {df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}")
    print(f"Entwicklung    [{dev.start:,}, {dev.end:,})  {df.index[dev.start]:%Y-%m-%d} .. "
          f"{df.index[dev.end-1]:%Y-%m-%d}")
    if oos:
        print(f"OOS (gesperrt) [{oos.start:,}, {oos.end:,})  {df.index[oos.start]:%Y-%m-%d} .. "
              f"{df.index[oos.end-1]:%Y-%m-%d}   locked="
              f"{cfg.walkforward.final_oos.locked}")
    print(f"Training       [{train_rng.start:,}, {train_rng.end:,})  {train_rng.length:,} Bars "
          f"= {train_rng.length/res.bars_per_year:.2f} Jahre")
    print(f"Validierung    [{val_rng.start:,}, {val_rng.end:,})  {val_rng.length:,} Bars "
          f"= {val_rng.length/res.bars_per_year:.2f} Jahre   Purge {res.walkforward.purge} Bars")
    print("=" * 100)

    # Scaler ausschliesslich auf dem Trainingsfenster.
    feats_train = compute_features(df.iloc[train_rng.start:train_rng.end], res.features,
                                   cfg.features.set)
    scaler = FeatureScaler.fit(
        feats_train, kind=cfg.features.scaler.kind,
        clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
    )
    full = build_dataset(df, cfg, scaler, segments=segments)
    train_ds = full.slice(train_rng.start, train_rng.end)
    val_ds = full.slice(val_rng.start, val_rng.end)

    bh = buy_and_hold(val_ds, cfg, with_costs=True)
    bh_free = buy_and_hold(val_ds, cfg, with_costs=False)
    rnd = random_policy(val_ds, cfg, seeds=cfg.evaluation.benchmarks.random_seeds)
    print("Messlatte auf dem Validierungsfenster:")
    print("  " + bh_free.summary_line("Buy&Hold ohne Kosten"))
    print("  " + bh.summary_line("Buy&Hold mit Kosten"))
    print("  " + rnd.summary_line("sharpe"))
    print()

    out_dir = ROOT / cfg.run.artifacts_dir / "models"
    exp_log = ExperimentLog(ROOT / cfg.run.artifacts_dir / "experiments.jsonl")
    results = []
    for seed in seeds:
        log.info("Training Seed %d ...", seed)
        result = train(cfg, train_ds, val_ds, seed=seed, out_dir=out_dir,
                       tag=args.tag, total_timesteps=args.steps)
        rpath = result.to_json(ROOT / cfg.run.artifacts_dir / "reports"
                               / f"train_{cfg.timeframe}_{cfg.reward.kind}_seed{seed}.json")
        m = result.final_val_metrics or {}
        sm = cfg.training.early_stopping.smoothing
        crit = (f"{cfg.training.early_stopping.metric} (Mittel aus {sm})" if sm > 1
                else cfg.training.early_stopping.metric)
        print(f"Seed {seed}: Auswahlkriterium {crit} "
              f"{result.best_metric:+.3f} bei {result.best_timesteps:,} Schritten "
              f"({result.total_timesteps_run:,} gelaufen, "
              f"{'Early Stop' if result.stopped_early else 'Budget erreicht'}, "
              f"{result.wall_seconds/60:.1f} min)")
        print(f"         Validierung: Rendite {m.get('net_return',0)*100:+.2f} %  "
              f"Sharpe {m.get('sharpe',0):+.3f}  MaxDD {m.get('max_drawdown',0)*100:.2f} %  "
              f"Trades {m.get('n_trades',0)}  Exposure {m.get('exposure',0)*100:.1f} %")
        print(f"         Bericht: {rpath.name}")
        results.append(result)
        entry = ExperimentEntry.from_config(
            cfg, kind="train", seed=seed, n_observations=val_rng.length,
            note=f"{'early stop' if result.stopped_early else 'budget erreicht'} "
                 f"@ {result.best_timesteps:,} Schritte",
        )
        entry.sharpe = m.get("sharpe")
        entry.net_return = m.get("net_return")
        entry.max_drawdown = m.get("max_drawdown")
        entry.n_trades = m.get("n_trades")
        exp_log.append(entry)

    if results:
        sharpes = [r.final_val_metrics["sharpe"] for r in results if r.final_val_metrics]
        rets = [r.final_val_metrics["net_return"] for r in results if r.final_val_metrics]
        import numpy as np
        print()
        print(f"Ueber {len(results)} Seeds: Sharpe {np.mean(sharpes):+.3f} "
              f"(Std {np.std(sharpes, ddof=1) if len(sharpes)>1 else 0:.3f})   "
              f"Rendite {np.mean(rets)*100:+.2f} % "
              f"(Std {np.std(rets, ddof=1)*100 if len(rets)>1 else 0:.2f} %)")
        print(f"Random-Policy Sharpe: Mittel {rnd.mean('sharpe'):+.3f}, "
              f"95 %-Quantil {rnd.quantile('sharpe', 0.95):+.3f}")
        beat = np.mean(sharpes) > rnd.quantile("sharpe", 0.95)
        print(f"-> Agent im Mittel {'OBERHALB' if beat else 'INNERHALB'} des "
              f"Zufallsbereichs (95 %-Quantil).")
        print()
        print("-" * 100)
        print(overfitting_warning(
            exp_log, best_sharpe_annualized=max(sharpes),
            bars_per_year=res.bars_per_year, n_observations=val_rng.length, kind="train",
        ))
        print("-" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
