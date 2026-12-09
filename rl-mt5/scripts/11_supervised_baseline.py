#!/usr/bin/env python3
"""Ueberwachter Klassifikator als Messlatte -- traegt das Signal nach Kosten?

    python scripts/11_supervised_baseline.py --timeframe H1
    python scripts/11_supervised_baseline.py --timeframe H1 H4 D1 \
        --thresholds 0 0.05 0.10 --max-folds 12

Der Signaltest zeigt auf H1 eine AUC von 0.561 fuer die handelbare Richtung,
5.9 Standardfehler ueber gemischten Labels. Es ist also Information da. Der
PPO-Agent liegt im Walk-Forward trotzdem brutto bei null.

Dieses Skript trennt die beiden Fragen. Es fittet je Fold einen
Klassifikator auf dem Trainingsfenster -- Scaler strikt train-only, wie im
RL -- und laesst ihn als Policy durch dasselbe Environment laufen, mit
denselben Kosten, Fills und Kennzahlen. Gemessen wird genau einmal auf dem
Testfenster.

Ist auch er negativ, reicht die Information nicht fuer den Spread, und kein
Lernverfahren aendert das. Ist er positiv und PPO nicht, schoepft PPO nicht
aus, was da ist.

Keine neue Strategie, sondern eine Diagnose: der Klassifikator sieht nur die
letzte Bar des Fensters und kennt keine Position, keinen Drawdown und keine
Haltedauer.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from rlmt5.benchmarks import buy_and_hold
from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.features import FeatureScaler, compute_features
from rlmt5.splits import walk_forward_folds
from rlmt5.experiment_log import ExperimentEntry, ExperimentLog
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
    ap.add_argument("--timeframe", nargs="*", default=["H1"])
    ap.add_argument("--thresholds", type=float, nargs="*",
                    default=[0.0, 0.05, 0.10, 0.15])
    ap.add_argument("--horizon", type=int, default=1,
                    help="Vorhersagehorizont in Bars")
    ap.add_argument("--max-folds", type=int, default=12)
    ap.add_argument("--features", choices=["v1", "v2", "beide"], default="v1")
    ap.add_argument("--cost-factor", type=float, default=1.0,
                    help="Spread und Slippage mal diesem Faktor. Ein Vorteil, "
                         "der bei doppeltem Spread verschwindet, ist keiner.")
    ap.add_argument("--profile", default=None,
                    help="Kostenprofil, z. B. tickmill oder tickmill_relativ")
    ap.add_argument("--min-holding", default=None,
                    help="env.limits.min_holding, z. B. 6h")
    ap.add_argument("--kind", choices=["boosting", "logreg"], default="boosting")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("supervised")

    base = Config.load(args.config)
    exp_log = ExperimentLog(ROOT / base.run.artifacts_dir / "experiments.jsonl")
    ov: dict = {}
    if args.features == "v2":
        satz = dict(V2_SET)
        satz.update({k: False for k in (
            "log_return", "atr_normalized_range", "atr_normalized_body",
            "atr_normalized_close_dist", "rsi", "macd", "bollinger_width",
            "volume_zscore", "atr_relative")})
        ov["features"] = {"set": satz}
    elif args.features == "beide":
        ov["features"] = {"set": dict(V2_SET)}
    if args.min_holding is not None:
        ov["env"] = {"limits": {"min_holding": args.min_holding}}
    if args.profile or args.cost_factor != 1.0:
        c = {}
        if args.profile:
            c["profile"] = args.profile
        if args.cost_factor != 1.0:
            c["spread_multiplier"] = args.cost_factor
            c["slippage_multiplier"] = args.cost_factor
        ov["costs"] = c
    if ov:
        base = base.with_overrides(ov)

    data_dir = ROOT / base.data.cache_dir

    print("=" * 112)
    print(f"Ueberwachte Messlatte   Profil {base.costs.profile}   "
          f"Features {args.features}   Modell {args.kind}   "
          f"Horizont {args.horizon} Bar(s)")
    if args.min_holding:
        print(f"Mindesthaltedauer {args.min_holding}")
    print("=" * 112)

    alles: list[dict] = []
    for tf in args.timeframe:
        pfad = parquet_path(data_dir, base.data.symbol, tf, base.data.source)
        if not pfad.exists():
            print(f"\n{tf}: keine Kursdaten. Uebersprungen.")
            continue
        cfg = base.with_overrides({"timeframe": tf})
        df = load_parquet(pfad)
        folds = walk_forward_folds(len(df), cfg)[:args.max_folds]
        if not folds:
            print(f"\n{tf}: keine Folds moeglich.")
            continue
        quality = data_dir / (f"quality_{cfg.data.source}_{cfg.data.symbol}_"
                              f"{tf}.json")
        segments = segments_from_report(str(quality)) if quality.exists() else None
        ziel = tradeable_target(df, horizon=args.horizon)

        print(f"\n{'#' * 112}")
        print(f"# {tf}   {len(df):,} Bars, {len(folds)} Folds, "
              f"min_holding {cfg.resolved.env.min_holding} Bars")
        print(f"{'#' * 112}")
        print(f"{'Schwelle':>9}{'Sharpe':>9}{'B&H Sh.':>9}{'Rendite':>10}"
              f"{'B&H Rend.':>11}{'Trades':>8}{'Haltedauer':>11}"
              f"{'Kosten':>9}{'> B&H':>8}{'positiv':>9}{'AUC(tr)':>9}")

        je_schwelle: dict[float, list[dict]] = {t: [] for t in args.thresholds}
        for fold in folds:
            # Scaler und Dataset genau wie im Walk-Forward.
            feats_tr = compute_features(
                df.iloc[fold.train.start:fold.train.end],
                cfg.resolved.features, cfg.features.set,
            )
            scaler = FeatureScaler.fit(
                feats_tr, kind=cfg.features.scaler.kind,
                clip_sigma=cfg.features.clip.sigma
                if cfg.features.clip.enabled else None,
            )
            voll = build_dataset(df, cfg, scaler, segments=segments)
            # Das Ziel der letzten Bars des Trainingsfensters liegt im
            # Validierungsfenster -- abschneiden, sonst ist es Leakage.
            tr_start, tr_ende = train_range_for_horizon(
                fold.train.start, fold.train.end, args.horizon)
            if tr_ende <= tr_start:
                continue
            try:
                res = fit_classifier(
                    voll, ziel, index_range=(tr_start, tr_ende),
                    kind=args.kind,
                )
            except ValueError as e:
                log.warning("Fold %d: %s", fold.number, e)
                continue
            test = voll.slice(fold.test.start, fold.test.end)
            bh = buy_and_hold(test, cfg, with_costs=True)
            for t in args.thresholds:
                m = evaluate_classifier(res, test, cfg, threshold=t)
                je_schwelle[t].append({
                    "fold": fold.number, "sharpe": m.sharpe,
                    "test_bars": fold.test.end - fold.test.start,
                    "net_return": m.net_return, "n_trades": m.n_trades,
                    "avg_holding_bars": m.avg_holding_bars,
                    "total_costs": m.total_costs,
                    "max_drawdown": m.max_drawdown,
                    "bh_sharpe": bh.sharpe, "bh_return": bh.net_return,
                    "train_auc": res.train_auc,
                })

        for t in args.thresholds:
            z = je_schwelle[t]
            if not z:
                continue
            s = np.array([x["sharpe"] for x in z])
            r = np.array([x["net_return"] for x in z])
            bs = np.array([x["bh_sharpe"] for x in z])
            br = np.array([x["bh_return"] for x in z])
            tr = np.array([x["n_trades"] for x in z])
            hd = np.array([x["avg_holding_bars"] for x in z], dtype=float)
            ko = np.array([x["total_costs"] for x in z])
            auc = np.array([x["train_auc"] for x in z])
            print(f"{t:>9.2f}{np.median(s):>+9.2f}{np.median(bs):>+9.2f}"
                  f"{np.median(r)*100:>+9.2f}%{np.median(br)*100:>+10.2f}%"
                  f"{np.median(tr):>8.0f}{np.nanmedian(hd):>11.1f}"
                  f"{np.median(ko):>8.0f}${int((s>bs).sum()):>5}/{len(z):<2}"
                  f"{int((r>0).sum()):>6}/{len(z):<2}{np.median(auc):>9.3f}")
            for x in z:
                e = ExperimentEntry.from_config(
                    cfg, kind="supervised", n_observations=x.get("test_bars"),
                    note=f"{tf}/{args.kind}/{args.features} h={args.horizon} "
                         f"min_hold={cfg.resolved.env.min_holding} "
                         f"thr={t:.2f} Fold {x.get('fold')}",
                )
                # Horizont, Schwelle und Modellart sind nicht im Fingerprint:
                # sie sind Skript-Argumente. Ohne sie waeren 168 Laeufe drei
                # Varianten, und die Latte entsprechend zu tief.
                e.variant = (f"supervised|{cfg.fingerprint()}|{tf}|{args.kind}"
                             f"|{args.features}|h{args.horizon}"
                             f"|mh{cfg.resolved.env.min_holding}|thr{t:.2f}")
                e.sharpe = x.get("sharpe")
                e.net_return = x.get("net_return")
                e.max_drawdown = x.get("max_drawdown")
                e.n_trades = x.get("n_trades")
                exp_log.append(e)
            alles.append({
                "timeframe": tf, "threshold": t, "features": args.features,
                "model": args.kind, "horizon": args.horizon,
                "min_holding": cfg.resolved.env.min_holding,
                "n_folds": len(z),
                "sharpe_median": float(np.median(s)),
                "sharpe_std": float(s.std(ddof=1)) if len(s) > 1 else float("nan"),
                "return_median": float(np.median(r)),
                "bh_sharpe_median": float(np.median(bs)),
                "bh_return_median": float(np.median(br)),
                "trades_median": float(np.median(tr)),
                "holding_median": float(np.nanmedian(hd)),
                "costs_median": float(np.median(ko)),
                "folds_beating_bh": int((s > bs).sum()),
                "folds_positive": int((r > 0).sum()),
                "train_auc_median": float(np.median(auc)),
                "folds": z,
            })

    if not alles:
        print("\nNichts gemessen.")
        return 1

    print("\n" + "=" * 112)
    print("Urteil")
    print("=" * 112)
    beste = max(alles, key=lambda z: z["sharpe_median"])
    print(f"Beste Kombination  {beste['timeframe']}, Schwelle "
          f"{beste['threshold']:.2f}: Sharpe {beste['sharpe_median']:+.2f} "
          f"gegen Buy-and-Hold {beste['bh_sharpe_median']:+.2f}, "
          f"{beste['folds_beating_bh']}/{beste['n_folds']} Folds besser")
    schlaegt = [z for z in alles
                if z["folds_beating_bh"] * 2 > z["n_folds"]]
    print(f"Kombinationen, die Buy-and-Hold in der Mehrheit der Folds "
          f"schlagen: {len(schlaegt)} von {len(alles)}")
    for z in schlaegt:
        print(f"  {z['timeframe']} Schwelle {z['threshold']:.2f}: "
              f"Sharpe {z['sharpe_median']:+.2f}, Rendite "
              f"{z['return_median']*100:+.2f} %, "
              f"{z['trades_median']:.0f} Trades")

    print()
    if beste["sharpe_median"] <= 0:
        print("Auch der ueberwachte Klassifikator ist nach Kosten negativ.")
        print("Die gemessene AUC traegt damit den Spread nicht. Das ist eine")
        print("Aussage ueber die Features und die Kosten, nicht ueber PPO:")
        print("mehr Trainingsschritte, mehr Seeds oder ein anderes Netz")
        print("aendern daran nichts.")
    elif beste["folds_beating_bh"] * 2 <= beste["n_folds"]:
        print("Der Klassifikator ist positiv, schlaegt Buy-and-Hold aber")
        print("nicht in der Mehrheit der Folds. Das Signal traegt also den")
        print("Spread, reicht aber nicht an Halten-und-Warten heran.")
    else:
        print("Der Klassifikator schlaegt Buy-and-Hold nach Kosten. Damit ist")
        print("belegt, dass PPO nicht ausschoepft, was in den Features steckt")
        print("-- die Arbeit liegt beim Lernverfahren, nicht an den Daten.")
        print("Vorsicht: diese Messlatte kennt keine Position und keinen")
        print("Drawdown; sie ist eine Diagnose, keine handelbare Strategie.")

    # Timeframe, Horizont und Bremse muessen in den Dateinamen: sonst
    # ueberschreibt der naechste Lauf den vorigen, und die Reihe, auf die
    # es hier gerade ankommt, ist weg.
    tfs = "-".join(args.timeframe)
    mh = (str(args.min_holding).replace(" ", "") if args.min_holding else "0")
    ziel_datei = (ROOT / base.run.artifacts_dir / "reports"
                  / (f"supervised_{args.profile or base.costs.profile}"
                     + (f"_x{args.cost_factor:g}" if args.cost_factor != 1.0 else "")
                     + f"_{tfs}"
                     + f"_{args.features}_{args.kind}_h{args.horizon}_mh{mh}.json"))
    ziel_datei.parent.mkdir(parents=True, exist_ok=True)
    ziel_datei.write_text(json.dumps(alles, indent=2), encoding="utf-8")
    print(f"\nBericht: {ziel_datei}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
