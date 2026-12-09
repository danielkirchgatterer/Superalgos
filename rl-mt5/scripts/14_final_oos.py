#!/usr/bin/env python3
"""Der gesperrte Out-of-Sample-Block. Einmal verwendbar.

    python scripts/14_final_oos.py --dry-run          # zeigt nur, was passieren wuerde
    python scripts/14_final_oos.py --unlock --horizon 6 --min-holding 6h \
        --profile tickmill_relativ --features beide --kind boosting

Dieser Block ist die letzten 15 Prozent der Historie. Er wurde waehrend der
ganzen Entwicklung von jeder Trainings- und Walk-Forward-Routine ausgeschlossen
(``splits.development_range``, ``assert_oos_untouched``), und zwar inklusive
Purge-Abstand, damit auch die Indikator-Rueckschau ihn nicht beruehrt.

WARUM ER EINMAL VERWENDBAR IST
Jede Messung auf denselben Daten, aus der eine Entscheidung folgt, verbraucht
deren Aussagekraft. Wer hier zwei Varianten probiert und die bessere nimmt,
hat ein zweites Entwicklungsfenster und keinen Out-of-Sample-Test mehr -- und
das ist nicht reparabel, auch nicht durch eine Korrekturrechnung. Deshalb:

  * Es wird GENAU EINE Variante gemessen, die vorher festgelegt ist.
  * Jede Verwendung wird im Experiment-Protokoll als ``kind="oos"``
    festgehalten, mit der Variante. Eine zweite Verwendung ist damit
    sichtbar und muss im Bericht stehen.
  * Das Skript verweigert eine zweite Verwendung, solange nicht ``--force``
    gesetzt ist, und schreibt dann eine Warnung in den Bericht.

Der Vergleich laeuft gegen Buy-and-Hold auf demselben Block, mit denselben
Kosten. Ein positives Ergebnis hier ist der erste Wert dieses Projekts, der
keine Mehrfachtest-Korrektur braucht. Ein negatives beendet die Frage.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from rlmt5.benchmarks import buy_and_hold, random_policy
from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.experiment_log import ExperimentEntry, ExperimentLog
from rlmt5.features import FeatureScaler, compute_features
from rlmt5.splits import development_range, final_oos_range
from rlmt5.supervised import (
    evaluate_classifier, fit_classifier, tradeable_target, train_range_for_horizon,
)

V2_SET = {
    "returns_multibar": True, "trend_slope": True, "vol_ratio": True,
    "atr_regime": True, "range_position": True, "time_of_day": True,
    "day_of_week": True,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", default="H1")
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--min-holding", default="6h")
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--features", choices=["v1", "v2", "beide"], default="beide")
    ap.add_argument("--kind", choices=["boosting", "logreg"], default="boosting")
    ap.add_argument("--profile", default="tickmill_relativ")
    ap.add_argument("--dry-run", action="store_true",
                    help="Nur zeigen, welcher Block und welche Variante gemessen "
                         "wuerden. Aendert nichts und verbraucht nichts.")
    ap.add_argument("--unlock", action="store_true",
                    help="Den gesperrten Block tatsaechlich verwenden.")
    ap.add_argument("--force", action="store_true",
                    help="Auch dann, wenn der Block schon einmal verwendet wurde. "
                         "Die Warnung steht danach im Bericht.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    base = Config.load(args.config)
    ov: dict = {"timeframe": args.timeframe,
                "costs": {"profile": args.profile},
                "env": {"limits": {"min_holding": args.min_holding}}}
    if args.features == "beide":
        ov["features"] = {"set": dict(V2_SET)}
    elif args.features == "v2":
        satz = dict(V2_SET)
        satz.update({k: False for k in (
            "log_return", "atr_normalized_range", "atr_normalized_body",
            "atr_normalized_close_dist", "rsi", "macd", "bollinger_width",
            "volume_zscore", "atr_relative")})
        ov["features"] = {"set": satz}
    cfg = base.with_overrides(ov)

    variante = (f"oos|{cfg.fingerprint()}|{args.timeframe}|{args.kind}"
                f"|{args.features}|h{args.horizon}"
                f"|mh{cfg.resolved.env.min_holding}|thr{args.threshold:.2f}")

    data_dir = ROOT / base.data.cache_dir
    pfad = parquet_path(data_dir, cfg.data.symbol, args.timeframe, cfg.data.source)
    if not pfad.exists():
        print(f"Keine Kursdaten: {pfad}")
        return 1
    df = load_parquet(pfad)
    n = len(df)
    oos = final_oos_range(n, cfg)
    if oos is None:
        print("Kein OOS-Block konfiguriert (walkforward.final_oos.enabled).")
        return 1
    dev = development_range(n, cfg)

    log = ExperimentLog(ROOT / cfg.run.artifacts_dir / "experiments.jsonl")
    frueher = [e for e in log.entries(kind="oos")]

    print("=" * 100)
    print("GESPERRTER OUT-OF-SAMPLE-BLOCK")
    print("=" * 100)
    print(f"  Timeframe            {args.timeframe}, {n:,} Bars")
    print(f"  Entwicklungsbereich  Bar 0 .. {dev.end:,}  "
          f"({df.index[0].date()} .. {df.index[dev.end-1].date()})")
    print(f"  Gesperrter Block     Bar {oos.start:,} .. {oos.end:,}  "
          f"({df.index[oos.start].date()} .. {df.index[oos.end-1].date()})")
    print(f"  Purge dazwischen     {cfg.resolved.walkforward.purge} Bars")
    print(f"  locked               {cfg.walkforward.final_oos.locked}")
    print(f"  Variante             {args.timeframe}/{args.kind}/{args.features} "
          f"h={args.horizon} min_hold={cfg.resolved.env.min_holding} "
          f"thr={args.threshold:.2f} Profil {cfg.costs.profile}")
    print(f"  Fruehere Verwendungen {len(frueher)}")
    for e in frueher:
        print(f"     {e.timestamp}  {e.note}")

    if args.dry_run or not args.unlock:
        print("\nNichts gemessen. --unlock setzen, um den Block zu verwenden.")
        print("Vorher lesen, was oben unter 'WARUM ER EINMAL VERWENDBAR IST' steht.")
        return 0

    if frueher and not args.force:
        print("\nABBRUCH: der Block wurde schon verwendet. Eine zweite Messung")
        print("macht ihn zu einem zweiten Entwicklungsfenster. Mit --force")
        print("trotzdem, dann steht die Warnung im Bericht.")
        return 2

    # Scaler und Modell NUR auf dem Entwicklungsbereich.
    quality = data_dir / (f"quality_{cfg.data.source}_{cfg.data.symbol}_"
                          f"{args.timeframe}.json")
    segments = segments_from_report(str(quality)) if quality.exists() else None
    feats_dev = compute_features(df.iloc[dev.start:dev.end],
                                 cfg.resolved.features, cfg.features.set)
    scaler = FeatureScaler.fit(
        feats_dev, kind=cfg.features.scaler.kind,
        clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
    )
    voll = build_dataset(df, cfg, scaler, segments=segments)
    ziel = tradeable_target(df, horizon=args.horizon)
    tr_start, tr_ende = train_range_for_horizon(dev.start, dev.end, args.horizon)
    res = fit_classifier(voll, ziel, index_range=(tr_start, tr_ende),
                         kind=args.kind)

    test = voll.slice(oos.start, oos.end)
    m = evaluate_classifier(res, test, cfg, threshold=args.threshold)
    bh = buy_and_hold(test, cfg, with_costs=True)
    rnd = random_policy(test, cfg, seeds=cfg.evaluation.benchmarks.random_seeds)

    print("\n" + "=" * 100)
    print("ERGEBNIS auf dem gesperrten Block")
    print("=" * 100)
    print(f"{'':22}{'Sharpe':>9}{'Sortino':>9}{'Rendite':>10}{'Max-DD':>9}"
          f"{'Trades':>8}{'Winrate':>9}{'Kosten':>9}")
    for name, x in (("Agent", m), ("Buy-and-Hold", bh), ("Random-Policy", rnd)):
        print(f"{name:22}{x.sharpe:>+9.2f}{x.sortino:>+9.2f}"
              f"{x.net_return*100:>+9.2f}%{x.max_drawdown*100:>8.2f}%"
              f"{x.n_trades:>8}{x.win_rate*100:>8.1f}%{x.total_costs:>9.0f}")
    print(f"\nTrain-AUC auf dem Entwicklungsbereich  {res.train_auc:.4f}")
    besser = m.sharpe > bh.sharpe
    print(f"Agent besser als Buy-and-Hold: {'JA' if besser else 'NEIN'}")

    e = ExperimentEntry.from_config(
        cfg, kind="oos", metrics=m,
        n_observations=oos.end - oos.start,
        note=(f"GESPERRTER BLOCK {df.index[oos.start].date()}.."
              f"{df.index[oos.end-1].date()}  "
              f"{args.timeframe}/{args.kind}/{args.features} h={args.horizon} "
              f"min_hold={cfg.resolved.env.min_holding} thr={args.threshold:.2f}"
              + ("  WARNUNG: zweite Verwendung (--force)" if frueher else "")),
    )
    e.variant = variante
    log.append(e)

    bericht = ROOT / cfg.run.artifacts_dir / "reports" / "final_oos.json"
    bericht.parent.mkdir(parents=True, exist_ok=True)
    frueherer_inhalt = json.loads(bericht.read_text()) if bericht.exists() else []
    if not isinstance(frueherer_inhalt, list):
        frueherer_inhalt = [frueherer_inhalt]
    frueherer_inhalt.append({
        "variant": variante,
        "timeframe": args.timeframe, "horizon": args.horizon,
        "min_holding": cfg.resolved.env.min_holding,
        "threshold": args.threshold, "features": args.features,
        "model": args.kind, "cost_profile": cfg.costs.profile,
        "oos_start": str(df.index[oos.start]), "oos_end": str(df.index[oos.end-1]),
        "oos_bars": oos.end - oos.start,
        "train_auc": float(res.train_auc),
        "agent": {"sharpe": m.sharpe, "sortino": m.sortino,
                  "net_return": m.net_return, "max_drawdown": m.max_drawdown,
                  "n_trades": m.n_trades, "win_rate": m.win_rate,
                  "profit_factor": m.profit_factor,
                  "avg_holding_bars": m.avg_holding_bars,
                  "total_costs": m.total_costs},
        "buy_and_hold": {"sharpe": bh.sharpe, "net_return": bh.net_return,
                         "max_drawdown": bh.max_drawdown},
        "random_policy": {"sharpe": rnd.sharpe, "net_return": rnd.net_return},
        "beats_buy_and_hold": bool(besser),
        "second_use": bool(frueher),
    })
    bericht.write_text(json.dumps(frueherer_inhalt, indent=2))
    print(f"\nProtokolliert als kind='oos'. Bericht: {bericht}")
    print("Dieser Block ist jetzt verbraucht. Jede weitere Messung darauf ist")
    print("eine Entwicklungsmessung und als solche zu berichten.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
