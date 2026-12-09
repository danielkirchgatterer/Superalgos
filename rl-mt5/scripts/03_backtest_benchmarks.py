#!/usr/bin/env python3
"""Benchmarks auf echten Daten: Buy-and-Hold und Random-Policy.

Noch ohne trainierten Agenten. Zweck: pruefen, dass Environment, Kosten und
Kennzahlen zusammenpassen, und die Messlatte festlegen, die ein Agent
ueberspringen muss.

    python scripts/03_backtest_benchmarks.py --timeframe H1 --profile tickmill
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5.benchmarks import buy_and_hold, price_return, random_policy
from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.features import FeatureScaler, compute_features


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="*", default=None)
    ap.add_argument("--profile", nargs="*", default=None, help="Kostenprofile zum Vergleich")
    ap.add_argument("--train-fraction", type=float, default=0.6)
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    base = Config.load(args.config)
    tfs = args.timeframe or [base.timeframe]
    profiles = args.profile or [base.costs.profile]

    for tf_name in tfs:
        for profile in profiles:
            cfg = base.with_overrides({"timeframe": tf_name, "costs": {"profile": profile}})
            res = cfg.resolved
            data_dir = ROOT / cfg.data.cache_dir
            path = parquet_path(data_dir, cfg.data.symbol, tf_name, cfg.data.source)
            report = data_dir / f"quality_{cfg.data.source}_{cfg.data.symbol}_{tf_name}.json"
            if not path.exists():
                print(f"{tf_name}: {path.name} fehlt - zuerst scripts/01_fetch_data.py")
                return 1

            df = load_parquet(path)
            segments = segments_from_report(str(report)) if report.exists() else None

            # Scaler ausschliesslich auf dem Trainingsteil fitten.
            split = int(len(df) * args.train_fraction)
            feats_train = compute_features(df.iloc[:split], res.features, cfg.features.set)
            scaler = FeatureScaler.fit(
                feats_train, kind=cfg.features.scaler.kind,
                clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
            )
            ds = build_dataset(df, cfg, scaler, segments=segments)
            test = ds.slice(split, ds.n_bars)

            years = test.n_bars / res.bars_per_year
            print("=" * 112)
            print(f"{tf_name}  Profil {profile}  |  Testteil ab {test.index[0]:%Y-%m-%d} "
                  f"({test.n_bars:,} Bars = {years:.2f} Jahre, {len(test.segments)} Segmente)")
            print(f"Preisentwicklung im Testteil: {price_return(test)*100:+.2f} % "
                  f"({test.open_[0]:,.0f} -> {test.close[-1]:,.0f} USD)")
            print("=" * 112)

            bh_free = buy_and_hold(test, cfg, with_costs=False)
            bh_cost = buy_and_hold(test, cfg, with_costs=True)
            print(bh_free.summary_line("Buy&Hold ohne Kosten"))
            print(bh_cost.summary_line("Buy&Hold mit Kosten"))
            print(f"{'':22s} davon Kosten {bh_cost.total_costs:>10,.0f} USD, "
                  f"Swap {bh_cost.total_swap:>10,.0f} USD "
                  f"(Startkapital {cfg.env.initial_equity:,.0f} USD, "
                  f"{cfg.env.position_size.lot} Lot)")

            rnd = random_policy(test, cfg, seeds=args.seeds)
            print(rnd.summary_line("sharpe"))
            print(rnd.summary_line("net_return"))
            worst = min(rnd.metrics, key=lambda m: m.net_return)
            best = max(rnd.metrics, key=lambda m: m.net_return)
            print(best.summary_line("Random bester Seed"))
            print(worst.summary_line("Random schlecht. Seed"))
            print(f"{'':22s} Random handelt im Mittel {rnd.mean('n_trades'):,.0f} Trades "
                  f"und zahlt {rnd.mean('total_costs'):,.0f} USD Kosten")
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
