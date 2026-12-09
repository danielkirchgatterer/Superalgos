#!/usr/bin/env python3
"""Kosten-Sensitivitaet: haelt der Vorteil auch bei doppeltem Spread?

    python scripts/08_spread_sensitivity.py --timeframe H1
    python scripts/08_spread_sensitivity.py --timeframe H1 --reward penalized \
        --factors 1 2 3

Es wird nicht neu trainiert. Die Modelle, die der Walk-Forward je Fold
ausgewaehlt hat, werden auf demselben Testfenster erneut gemessen -- nur mit
hoeheren Kosten. Das ist die richtige Richtung: trainiert wird auf den
angesetzten Kosten, geprueft wird, ob der Vorteil einen Irrtum in dieser
Annahme uebersteht.

Der angesetzte Spread ist eine Annahme. Tickmill nennt 24.90 USD als
"typical", nicht als Obergrenze; in Volatilitaet weitet er sich, und zwar in
genau den Momenten, in denen ein Modell handeln will. Ein Ergebnis, das bei
2x verschwindet, ist kein Ergebnis.

Buy-and-Hold wird mitskaliert, aber es handelt nur zweimal -- der Vergleich
verschiebt sich daher systematisch zu Buy-and-Holds Gunsten, je mehr der
Agent handelt. Genau das ist die Frage.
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
from rlmt5.dataset import segments_from_report
from rlmt5.dataset import build_dataset
from rlmt5.train import evaluate_model
from rlmt5.features import FeatureScaler, compute_features
from rlmt5.splits import walk_forward_folds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", default=None)
    ap.add_argument("--reward", nargs="*", default=None,
                    choices=["pnl", "diff_sharpe", "penalized"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--factors", type=float, nargs="*", default=[1.0, 2.0, 3.0],
                    help="Multiplikatoren auf Spread und Slippage")
    ap.add_argument("--max-folds", type=int, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("sensitivity")

    base = Config.load(args.config)
    ov = {}
    if args.timeframe:
        ov["timeframe"] = args.timeframe
    if args.profile:
        ov["costs"] = {"profile": args.profile}
    if ov:
        base = base.with_overrides(ov)

    data_dir = ROOT / base.data.cache_dir
    path = parquet_path(data_dir, base.data.symbol, base.timeframe, base.data.source)
    if not path.exists():
        print(f"{path.name} fehlt - zuerst scripts/01_fetch_data.py ausfuehren.")
        return 1
    df = load_parquet(path)

    # Dieselben Segmente wie im Walk-Forward, aus demselben Qualitaetsbericht.
    quality = data_dir / (f"quality_{base.data.source}_{base.data.symbol}_"
                          f"{base.timeframe}.json")
    segments = segments_from_report(str(quality)) if quality.exists() else None
    if segments is None:
        print(f"Warnung: {quality.name} fehlt. Ohne Segmentgrenzen koennen "
              f"Episoden ueber Datenluecken laufen; das Ergebnis weicht dann "
              f"vom Walk-Forward ab.")

    kinds = args.reward or base.multi_tf.reward_kinds
    report_dir = ROOT / base.run.artifacts_dir / "reports"
    folds_all = walk_forward_folds(len(df), base)

    print("=" * 108)
    print(f"Kosten-Sensitivitaet  {base.timeframe}  Profil {base.costs.profile}")
    print(f"Faktoren auf Spread und Slippage: "
          f"{', '.join(f'{f:g}x' for f in args.factors)}")
    print("=" * 108)

    ergebnisse: dict[str, dict[float, dict]] = {}
    for kind in kinds:
        wf = report_dir / f"walkforward_{base.timeframe}_{kind}.json"
        if not wf.exists():
            print(f"\n{kind}: kein Walk-Forward-Bericht ({wf.name}). Uebersprungen.")
            continue
        bericht = json.loads(wf.read_text(encoding="utf-8"))
        folds = bericht.get("folds", [])
        if args.max_folds:
            folds = folds[:args.max_folds]
        if not folds:
            print(f"\n{kind}: Bericht enthaelt keine Folds. Uebersprungen.")
            continue

        ergebnisse[kind] = {}
        print(f"\n{'#' * 108}")
        print(f"# Reward {kind}   {len(folds)} Folds aus {wf.name}")
        print(f"{'#' * 108}")
        print(f"{'Faktor':>7}{'Agent Sharpe':>14}{'B&H Sharpe':>12}"
              f"{'Agent Rend.':>13}{'B&H Rend.':>12}{'> B&H':>8}"
              f"{'positiv':>9}{'Trades':>8}")

        # Aeussere Schleife ueber die Folds, innere ueber die Faktoren:
        # Features und Scaler haengen nicht an den Kosten, also je Fold
        # einmal. Andernfalls werden die Features je Faktor neu gerechnet,
        # was bei 24 Folds und drei Faktoren das Dreifache kostet.
        from stable_baselines3 import PPO
        sammlung: dict[float, dict[str, list]] = {
            f: {"a_sharpe": [], "b_sharpe": [], "a_ret": [], "b_ret": [],
                "trades": [], "besser": 0, "positiv": 0}
            for f in args.factors
        }
        for f in folds:
            nr = int(f["number"])
            treffer = [x for x in folds_all if x.number == nr]
            if not treffer:
                continue
            fold = treffer[0]
            modell = None
            for sd in f.get("per_seed", []):
                if sd.get("seed") == f.get("best_seed"):
                    modell = sd.get("model_path")
            if not modell or not Path(modell).exists():
                log.warning("Fold %d: Modell fehlt (%s)", nr, modell)
                continue

            # Scaler genau wie im Walk-Forward: nur auf dem Trainingsfenster.
            cfg0 = base.with_overrides({"reward": {"kind": kind}})
            feats = compute_features(
                df.iloc[fold.train.start:fold.train.end],
                cfg0.resolved.features, cfg0.features.set,
            )
            scaler = FeatureScaler.fit(
                feats, kind=cfg0.features.scaler.kind,
                clip_sigma=cfg0.features.clip.sigma
                if cfg0.features.clip.enabled else None,
            )
            m = PPO.load(modell, device="cpu")

            for faktor in args.factors:
                cfg = base.with_overrides({
                    "reward": {"kind": kind},
                    "costs": {"spread_multiplier": faktor,
                              "slippage_multiplier": faktor},
                })
                voll = build_dataset(df, cfg, scaler, segments=segments)
                test = voll.slice(fold.test.start, fold.test.end)
                am = evaluate_model(m, test, cfg)
                bh = buy_and_hold(test, cfg, with_costs=True)
                z = sammlung[faktor]
                z["a_sharpe"].append(am.sharpe)
                z["b_sharpe"].append(bh.sharpe)
                z["a_ret"].append(am.net_return)
                z["b_ret"].append(bh.net_return)
                z["trades"].append(am.n_trades)
                if am.sharpe > bh.sharpe:
                    z["besser"] += 1
                if am.net_return > 0:
                    z["positiv"] += 1

        for faktor in args.factors:
            d = sammlung[faktor]
            a_sharpe, b_sharpe = d["a_sharpe"], d["b_sharpe"]
            a_ret, b_ret, trades = d["a_ret"], d["b_ret"], d["trades"]
            besser, positiv = d["besser"], d["positiv"]

            if not a_sharpe:
                print(f"{faktor:>6.0f}x   keine auswertbaren Folds")
                continue
            z = {
                "agent_sharpe_median": float(np.median(a_sharpe)),
                "buy_hold_sharpe_median": float(np.median(b_sharpe)),
                "agent_return_median": float(np.median(a_ret)),
                "buy_hold_return_median": float(np.median(b_ret)),
                "folds_beating_buy_hold": besser,
                "folds_positive": positiv,
                "n_folds": len(a_sharpe),
                "trades_median": float(np.median(trades)),
            }
            ergebnisse[kind][faktor] = z
            print(f"{faktor:>6.0f}x{z['agent_sharpe_median']:>+14.2f}"
                  f"{z['buy_hold_sharpe_median']:>+12.2f}"
                  f"{z['agent_return_median']*100:>+12.2f} %"
                  f"{z['buy_hold_return_median']*100:>+11.2f} %"
                  f"{besser:>5}/{z['n_folds']:<2}"
                  f"{positiv:>6}/{z['n_folds']:<2}"
                  f"{z['trades_median']:>8.0f}")

    if not ergebnisse:
        print("\nKeine Ergebnisse. Zuerst scripts/05_walkforward.py ausfuehren.")
        return 1

    print("\n" + "=" * 108)
    print("Urteil:")
    for kind, nach_faktor in ergebnisse.items():
        if 1.0 not in nach_faktor or len(nach_faktor) < 2:
            continue
        basis = nach_faktor[1.0]
        hoechst = max(f for f in nach_faktor if f > 1.0)
        stress = nach_faktor[hoechst]
        d_sharpe = stress["agent_sharpe_median"] - basis["agent_sharpe_median"]
        print(f"\n  {kind}:")
        print(f"    Sharpe 1x {basis['agent_sharpe_median']:+.2f} "
              f"-> {hoechst:g}x {stress['agent_sharpe_median']:+.2f} "
              f"({d_sharpe:+.2f})")
        print(f"    Besser als Buy-and-Hold: {basis['folds_beating_buy_hold']}"
              f"/{basis['n_folds']} bei 1x, "
              f"{stress['folds_beating_buy_hold']}/{stress['n_folds']} "
              f"bei {hoechst:g}x")
        if basis["agent_sharpe_median"] <= 0:
            print("    Schon bei den angesetzten Kosten kein Vorteil. Die "
                  "Sensitivitaet aendert daran nichts.")
        elif stress["agent_sharpe_median"] <= 0:
            print(f"    Der Vorteil verschwindet bei {hoechst:g}x. Er haengt "
                  "damit an der Kostenannahme und nicht am Modell.")
        elif stress["folds_beating_buy_hold"] * 2 <= stress["n_folds"]:
            print(f"    Bei {hoechst:g}x schlaegt der Agent Buy-and-Hold in "
                  "hoechstens der Haelfte der Folds. Kein belastbarer Vorteil.")
        else:
            print(f"    Der Vorteil haelt bis {hoechst:g}x. Das ist die "
                  "Mindestanforderung, kein Beleg fuer Eignung.")

    ziel = report_dir / f"spread_sensitivity_{base.timeframe}.json"
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(json.dumps(
        {"timeframe": base.timeframe, "profile": base.costs.profile,
         "factors": args.factors,
         "results": {k: {str(f): v for f, v in d.items()}
                     for k, d in ergebnisse.items()}},
        indent=2), encoding="utf-8")
    print(f"\nBericht: {ziel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
