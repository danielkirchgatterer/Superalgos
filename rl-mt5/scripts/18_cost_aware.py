#!/usr/bin/env python3
"""Kostenbewusste Schwelle: handeln nur, wo der Vorteil die Kosten deckt.

    python scripts/18_cost_aware.py --timeframe H1 --max-folds 24

WORAUS DAS FOLGT

Das Overlay aus Regimefilter und Modell (scripts/17_overlay.py) ist negativ,
und der Grund ist diagnostisch: der Filter nimmt die Haelfte der Positionen
weg, aber nicht bevorzugt die schlechten. Ein langsames, vom Modell
unabhaengiges Signal vetoed die vorteilhaften Positionen ungefaehr so oft wie
die anderen.

Daraus folgt, wonach gefiltert werden muss: nicht nach einem fremden Signal,
sondern nach dem Vorteil des Modells selbst, gemessen gegen die Kosten. Die
Huerde ist hergeleitet (scripts/12_breakeven.py):

    p* = 0.5 + k / (2m),  noetiger Abstand zu 0.5:  e = k / (2m)

``k`` sind die Round-Trip-Kosten, ``m`` die erwartete absolute Bewegung ueber
den Horizont, beides als Anteil des Nominals. Beides schwankt je Bar -- ``k``
beim festen USD-Spread um den Faktor 15 ueber den Kursbereich, ``m`` mit der
Volatilitaet. Die Schwelle wird darum je Bar gerechnet statt einmal gewaehlt.

VORREGISTRIERT, VOR DER ERSTEN MESSUNG FESTGELEGT

  Schwelle     e = k/(2m) je Bar, gerechnet. Keine freie Zahl.
  Gefittet     genau ein Skalar je Fold, auf dem Trainingsfenster: das
               Verhaeltnis von mittlerer Bewegung ueber h Bars zu ATR/Kurs.
  Rest         wie beim Vergleichswert: Horizont 6, Mindesthaltedauer 6h,
               beide Merkmalssaetze, Profil tickmill_relativ.
  Messlatte    dasselbe Modell mit fester Schwelle 0 auf denselben Folds.

Die festen Schwellen laufen als Breitenpruefung mit und werden NICHT zur
Auswahl benutzt. ``--edge-factor`` skaliert die gerechnete Schwelle und dient
demselben Zweck: 1.0 ist die Herleitung, alles andere ist Sensitivitaet.

Der gesperrte Out-of-Sample-Block wird nicht angefasst.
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

from rlmt5.benchmarks import buy_and_hold, signal_policy
from rlmt5.config import Config
from rlmt5.costaware import (actions_from_probability, fit_edge_model,
                             probabilities, required_edge,
                             roundtrip_cost_fraction)
from rlmt5.costs import CostModel
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.experiment_log import ExperimentEntry, ExperimentLog
from rlmt5.features import FeatureScaler, compute_features, feature_set_override
from rlmt5.splits import walk_forward_folds
from rlmt5.stats import sign_test
from rlmt5.supervised import (fit_classifier, tradeable_target,
                              train_range_for_horizon)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="*", default=["H1"])
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--max-folds", type=int, default=24)
    ap.add_argument("--features", choices=["v1", "v2", "beide"], default="beide")
    ap.add_argument("--profile", default="tickmill_relativ")
    ap.add_argument("--min-holding", default="6h")
    ap.add_argument("--kind", choices=["boosting", "logreg"], default="boosting")
    ap.add_argument("--fixed-thresholds", type=float, nargs="*",
                    default=[0.0, 0.05, 0.10],
                    help="Feste Schwellen zum Vergleich. 0 ist die Messlatte.")
    ap.add_argument("--edge-factors", type=float, nargs="*",
                    default=[0.5, 1.0, 2.0],
                    help="Skalierung der gerechneten Schwelle. 1.0 ist die "
                         "Herleitung, die anderen sind Sensitivitaet.")
    ap.add_argument("--lots", type=float, default=0.10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("costaware")

    base = Config.load(args.config)
    exp_log = ExperimentLog(ROOT / base.run.artifacts_dir / "experiments.jsonl")
    ov: dict = {}
    satz = feature_set_override(args.features)
    if satz:
        ov["features"] = satz
    if args.min_holding is not None:
        ov["env"] = {"limits": {"min_holding": args.min_holding}}
    if args.profile:
        ov["costs"] = {"profile": args.profile}
    if ov:
        base = base.with_overrides(ov)
    data_dir = ROOT / base.data.cache_dir

    print("=" * 118)
    print(f"Kostenbewusste Schwelle e = k/(2m)   Profil {base.costs.profile}   "
          f"Features {args.features}   Modell {args.kind}   "
          f"Horizont {args.horizon}")
    print(f"Vorregistriert: edge_factor 1.0, Mindesthaltedauer "
          f"{args.min_holding}. Messlatte: feste Schwelle 0.")
    print("=" * 118)

    alles: list[dict] = []
    for tf in args.timeframe:
        pfad = parquet_path(data_dir, base.data.symbol, tf, base.data.source)
        if not pfad.exists():
            print(f"\n{tf}: keine Kursdaten. Uebersprungen.")
            continue
        cfg = base.with_overrides({"timeframe": tf})
        res_cfg = cfg.resolved
        cm = CostModel(cfg.cost_profile)
        df = load_parquet(pfad)
        folds = walk_forward_folds(len(df), cfg)[:args.max_folds]
        if not folds:
            print(f"\n{tf}: keine Folds moeglich.")
            continue
        quality = data_dir / (f"quality_{cfg.data.source}_{cfg.data.symbol}_"
                              f"{tf}.json")
        segments = segments_from_report(str(quality)) if quality.exists() else None
        ziel = tradeable_target(df, horizon=args.horizon)

        se = (res_cfg.bars_per_year
              / max(folds[0].test.end - folds[0].test.start, 1)) ** 0.5
        print(f"\n{'#' * 118}")
        print(f"# {tf}   {len(df):,} Bars, {len(folds)} Folds, "
              f"min_holding {res_cfg.env.min_holding} Bars, "
              f"SE je Fold +-{se:.2f}, SE des Medians +-{se/len(folds)**0.5:.2f}")
        print(f"{'#' * 118}")

        je_fall: dict[str, list[dict]] = {}
        edge_infos: list[dict] = []
        for fold in folds:
            feats_tr = compute_features(
                df.iloc[fold.train.start:fold.train.end],
                res_cfg.features, cfg.features.set,
            )
            scaler = FeatureScaler.fit(
                feats_tr, kind=cfg.features.scaler.kind,
                clip_sigma=cfg.features.clip.sigma
                if cfg.features.clip.enabled else None,
            )
            voll = build_dataset(df, cfg, scaler, segments=segments)
            tr_start, tr_ende = train_range_for_horizon(
                fold.train.start, fold.train.end, args.horizon)
            if tr_ende <= tr_start:
                continue
            try:
                fit = fit_classifier(voll, ziel, index_range=(tr_start, tr_ende),
                                     kind=args.kind)
                # Der eine Skalar, und er wird auf demselben Fenster gemessen
                # wie der Klassifikator, mit demselben Horizontabschnitt.
                em = fit_edge_model(voll.close, voll.atr, horizon=args.horizon,
                                    index_range=(fold.train.start, fold.train.end))
            except ValueError as e:
                log.warning("Fold %d: %s", fold.number, e)
                continue

            test = voll.slice(fold.test.start, fold.test.end)
            bh = buy_and_hold(test, cfg, with_costs=True)
            p = probabilities(fit.model, test.features, valid=test.valid)
            k = roundtrip_cost_fraction(cm, test.close, lots=args.lots)
            e_basis = required_edge(k, test.atr, test.close, em)
            endlich = np.isfinite(e_basis)
            edge_infos.append({
                "fold": fold.number, "atr_to_move": em.atr_to_move,
                "implied_sqrt_h": em.implied_sqrt_h,
                "median_required_edge": float(np.median(e_basis[endlich]))
                if endlich.any() else float("nan"),
                "median_cost_fraction": float(np.median(k[np.isfinite(k)])),
                "n_infinite_edge": int((~endlich).sum()),
            })

            faelle: list[tuple[str, np.ndarray]] = []
            for t in args.fixed_thresholds:
                faelle.append((f"fest {t:.2f}",
                               actions_from_probability(p, np.full(len(p), t))))
            for f in args.edge_factors:
                faelle.append((f"gerechnet x{f:g}",
                               actions_from_probability(p, e_basis * f)))
            for name, act in faelle:
                m = signal_policy(test, cfg, act)
                je_fall.setdefault(name, []).append({
                    "fold": fold.number,
                    "test_start": str(voll.index[fold.test.start]),
                    "test_end": str(voll.index[fold.test.end - 1]),
                    "sharpe": m.sharpe, "net_return": m.net_return,
                    "max_drawdown": m.max_drawdown, "n_trades": m.n_trades,
                    "avg_holding_bars": m.avg_holding_bars,
                    "total_costs": m.total_costs,
                    "test_bars": fold.test.end - fold.test.start,
                    "exposure": float(np.mean(act != 1)),
                    "bh_sharpe": bh.sharpe, "bh_return": bh.net_return,
                    "bh_max_drawdown": bh.max_drawdown,
                })

        if not je_fall:
            print(f"{tf}: nichts gemessen.")
            continue

        if edge_infos:
            a2m = np.array([x["atr_to_move"] for x in edge_infos])
            re_med = np.array([x["median_required_edge"] for x in edge_infos])
            print(f"  Gefitteter Skalar ATR->Bewegung: "
                  f"{a2m.min():.3f} .. {a2m.max():.3f} "
                  f"(Irrfahrt waere {edge_infos[0]['implied_sqrt_h']:.3f})")
            print(f"  Gerechnete Schwelle, Median je Fold: "
                  f"{np.nanmin(re_med):.4f} .. {np.nanmax(re_med):.4f} "
                  f"(= {np.nanmedian(re_med)*100:.2f} Prozentpunkte ueber 0.5 "
                  f"im Median)")
            print(f"  Round-Trip-Kosten, Median: "
                  f"{np.median([x['median_cost_fraction'] for x in edge_infos])*100:.4f} %")

        print(f"\n{'Schwelle':16}{'Folds':>7}{'Sharpe~':>9}{'B&H~':>8}"
              f"{'Rend~':>8}{'MaxDD~':>8}{'Rd/DD~':>8}{'Trades~':>9}"
              f"{'imMarkt':>9}{'>B&H':>7}{'pos':>7}")
        basis = None
        for name, z in je_fall.items():
            s = np.array([x["sharpe"] for x in z])
            dd = np.array([x["max_drawdown"] for x in z])
            bs = np.array([x["bh_sharpe"] for x in z])
            r = np.array([x["net_return"] for x in z])
            tr = np.array([x["n_trades"] for x in z])
            ex = np.array([x["exposure"] for x in z])
            rd = np.median([x["net_return"] / x["max_drawdown"]
                            if x["max_drawdown"] > 0 else 0.0 for x in z])
            marke = ("  <-- vorregistriert" if name == "gerechnet x1"
                     else ("  <-- Messlatte" if name == "fest 0.00" else ""))
            print(f"{name:16}{len(z):>7}{np.median(s):>+9.2f}"
                  f"{np.median(bs):>+8.2f}{np.median(r):>+8.1%}"
                  f"{np.median(dd):>8.1%}{rd:>+8.2f}{np.median(tr):>9.0f}"
                  f"{np.mean(ex):>9.0%}"
                  f"{int((s > bs).sum()):>4}/{len(z):<2}"
                  f"{int((s > 0).sum()):>4}/{len(z):<2}{marke}")
            eintrag = {
                "timeframe": tf, "threshold_kind": name,
                "preregistered": name == "gerechnet x1",
                "n_folds": len(z),
                "median_sharpe": float(np.median(s)),
                "median_bh_sharpe": float(np.median(bs)),
                "median_net_return": float(np.median(r)),
                "median_max_drawdown": float(np.median(dd)),
                "median_return_over_drawdown": float(rd),
                "median_n_trades": float(np.median(tr)),
                "mean_exposure": float(np.mean(ex)),
                "folds_better_than_bh": int((s > bs).sum()),
                "folds_positive": int((s > 0).sum()),
                "standard_error_per_fold": se,
                "standard_error_of_median": se / len(z) ** 0.5,
                "edge_models": edge_infos,
                "folds": z,
            }
            if name == "fest 0.00":
                basis = eintrag
            alles.append(eintrag)
            for x in z:
                en = ExperimentEntry.from_config(
                    cfg, kind="costaware",
                    n_observations=x["test_bars"],
                    note=(f"{tf}/{name}/{args.kind}/{args.features} "
                          f"h={args.horizon} Fold {x['fold']}"),
                )
                en.variant = (f"costaware|{cfg.fingerprint()}|{tf}|{name}"
                              f"|{args.kind}|{args.features}|h{args.horizon}")
                en.sharpe = x["sharpe"]
                en.net_return = x["net_return"]
                en.max_drawdown = x["max_drawdown"]
                en.n_trades = x["n_trades"]
                exp_log.append(en)

        if basis is not None:
            print(f"\n  Gegen die Messlatte (feste Schwelle 0, Median "
                  f"{basis['median_sharpe']:+.2f}, Rd/DD "
                  f"{basis['median_return_over_drawdown']:+.2f}, "
                  f"imMarkt {basis['mean_exposure']:.0%}):")
            nach_fold = {x["test_start"]: x for x in basis["folds"]}
            for e in alles:
                if e["timeframe"] != tf or e["threshold_kind"] == "fest 0.00":
                    continue
                paare = [(nach_fold[x["test_start"]], x) for x in e["folds"]
                         if x["test_start"] in nach_fold]
                if not paare:
                    continue
                vz = sign_test([q[1]["sharpe"] for q in paare],
                               [q[0]["sharpe"] for q in paare])
                d = e["median_sharpe"] - basis["median_sharpe"]
                drd = (e["median_return_over_drawdown"]
                       - basis["median_return_over_drawdown"])
                marke = "  <-- vorregistriert" if e["preregistered"] else ""
                print(f"    {e['threshold_kind']:16} Sharpe {d:+.2f} "
                      f"({d/e['standard_error_of_median']:+.1f} SE), "
                      f"Rd/DD {drd:+.2f}, besser "
                      f"{vz['a_besser']}/{len(paare)} "
                      f"(p={vz['p_a_besser']:.3f}){marke}")
                e["vs_baseline"] = {
                    "delta_median_sharpe": d,
                    "delta_in_se": d / e["standard_error_of_median"],
                    "delta_return_over_drawdown": drd,
                    "folds_higher": vz["a_besser"],
                    "folds_lower": vz["b_besser"],
                    "sign_test_p": vz["p_a_besser"],
                    "n_pairs": len(paare),
                }

    if not alles:
        print("Nichts gemessen.")
        return 1
    ziel_pfad = Path(args.out) if args.out else (
        ROOT / base.run.artifacts_dir / "reports" / "cost_aware.json")
    ziel_pfad.parent.mkdir(parents=True, exist_ok=True)
    ziel_pfad.write_text(json.dumps(alles, indent=2) + "\n")
    print(f"\nBericht: {ziel_pfad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
