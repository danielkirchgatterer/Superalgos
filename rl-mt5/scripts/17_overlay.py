#!/usr/bin/env python3
"""Regimefilter als Risikobudget ueber dem gelernten Modell.

    python scripts/17_overlay.py --timeframe H1 --profile tickmill_relativ \
        --features beide --horizon 6 --min-holding 6h

Zwei Befunde stehen in docs/RESULTS.md nebeneinander. Der Klassifikator
traegt eine Richtung, die nach Kosten knapp ueber null liegt. Der
regelbasierte Long/Flat-Filter hebt den Sharpe nicht, senkt aber den
Maximalverlust in 19 von 21 Fenster/TF-Kombinationen.

Das sind verschiedene Groessen: das Modell entscheidet die RICHTUNG, der
Filter das RISIKOBUDGET. Dieses Skript legt das eine ueber das andere statt
sie gegeneinander zu stellen, und zwar je Fold im Walk-Forward -- Scaler und
Modell strikt auf dem Trainingsfenster, gemessen genau einmal auf dem
Testfenster.

VORREGISTRIERT, VOR DER ERSTEN MESSUNG FESTGELEGT

  Regel        agreement: Position nur, wenn Modell und Regime in dieselbe
               Richtung zeigen, sonst flat. Folgt aus der Rollenverteilung --
               ein Budget kann Risiko nur wegnehmen, nie hinzufuegen.
  SMA-Fenster  200 Tage (Faber 2007), von aussen vorgegeben.
  Rest         die Konfiguration, die den Vergleichswert erzeugt hat:
               Horizont 6, Mindesthaltedauer 6h, beide Merkmalssaetze,
               Schwelle 0, Profil tickmill_relativ.

Alles andere -- veto_long, andere SMA-Fenster -- laeuft als Breitenpruefung
mit und wird NICHT zur Auswahl benutzt. Die Messlatte in jeder Tabelle ist
model_only: dasselbe Modell ohne Overlay, auf denselben Folds.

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
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.experiment_log import ExperimentEntry, ExperimentLog
from rlmt5.features import FeatureScaler, compute_features, feature_set_override
from rlmt5.overlay import (COMBINERS, PREREGISTERED, classifier_actions,
                           exposure, regime_direction)
from rlmt5.splits import walk_forward_folds
from rlmt5.stats import sign_test
from rlmt5.supervised import (fit_classifier, tradeable_target,
                              train_range_for_horizon)

VORREGISTRIERT_TAGE = 200
SPANNE_TAGE = (50, 100, 200, 400)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="*", default=["H1"])
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--max-folds", type=int, default=24)
    ap.add_argument("--features", choices=["v1", "v2", "beide"], default="beide")
    ap.add_argument("--profile", default="tickmill_relativ")
    ap.add_argument("--min-holding", default="6h")
    ap.add_argument("--kind", choices=["boosting", "logreg"], default="boosting")
    ap.add_argument("--sma-days", type=int, nargs="*", default=list(SPANNE_TAGE))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("overlay")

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

    print("=" * 112)
    print(f"Regimefilter als Risikobudget ueber dem Modell   "
          f"Profil {base.costs.profile}   Features {args.features}   "
          f"Modell {args.kind}   Horizont {args.horizon}")
    print(f"Vorregistriert: Regel {PREREGISTERED}, SMA "
          f"{VORREGISTRIERT_TAGE}d, Mindesthaltedauer {args.min_holding}, "
          f"Schwelle {args.threshold}")
    print("=" * 112)

    alles: list[dict] = []
    for tf in args.timeframe:
        pfad = parquet_path(data_dir, base.data.symbol, tf, base.data.source)
        if not pfad.exists():
            print(f"\n{tf}: keine Kursdaten. Uebersprungen.")
            continue
        cfg = base.with_overrides({"timeframe": tf})
        res_cfg = cfg.resolved
        df = load_parquet(pfad)
        folds = walk_forward_folds(len(df), cfg)[:args.max_folds]
        if not folds:
            print(f"\n{tf}: keine Folds moeglich.")
            continue
        quality = data_dir / (f"quality_{cfg.data.source}_{cfg.data.symbol}_"
                              f"{tf}.json")
        segments = segments_from_report(str(quality)) if quality.exists() else None
        ziel = tradeable_target(df, horizon=args.horizon)

        se = (res_cfg.bars_per_year / max(folds[0].test.end - folds[0].test.start, 1)) ** 0.5
        print(f"\n{'#' * 112}")
        print(f"# {tf}   {len(df):,} Bars, {len(folds)} Folds, "
              f"min_holding {res_cfg.env.min_holding} Bars, "
              f"SE je Fold +-{se:.2f}, SE des Medians +-{se/len(folds)**0.5:.2f}")
        print(f"{'#' * 112}")

        # je (regel, sma_tage) -> Liste von Folds
        je_fall: dict[tuple[str, int], list[dict]] = {}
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
            except ValueError as e:
                log.warning("Fold %d: %s", fold.number, e)
                continue

            test = voll.slice(fold.test.start, fold.test.end)
            bh = buy_and_hold(test, cfg, with_costs=True)
            m_act = classifier_actions(fit.model, test.features,
                                       threshold=args.threshold,
                                       valid=test.valid)
            for tage in args.sma_days:
                bars = res_cfg.timeframe.to_bars(f"{tage}d")
                # Regime auf der GANZEN Reihe, dann auf das Testfenster
                # geschnitten: der Vorlauf des SMA kommt damit aus Bars VOR
                # dem Fenster, und jede Bar sieht nur ihre Vergangenheit.
                reg = regime_direction(voll.close, bars)[fold.test.start:fold.test.end]
                for regel, fn in COMBINERS.items():
                    if regel == "model_only" and tage != args.sma_days[0]:
                        continue            # Messlatte haengt nicht am SMA
                    act = fn(m_act, reg)
                    m = signal_policy(test, cfg, act)
                    je_fall.setdefault((regel, tage), []).append({
                        "fold": fold.number,
                        "test_start": str(voll.index[fold.test.start]),
                        "test_end": str(voll.index[fold.test.end - 1]),
                        "sharpe": m.sharpe, "net_return": m.net_return,
                        "max_drawdown": m.max_drawdown,
                        "n_trades": m.n_trades,
                        "avg_holding_bars": m.avg_holding_bars,
                        "total_costs": m.total_costs,
                        "test_bars": fold.test.end - fold.test.start,
                        "exposure": exposure(act),
                        "bh_sharpe": bh.sharpe, "bh_return": bh.net_return,
                        "bh_max_drawdown": bh.max_drawdown,
                    })

        if not je_fall:
            print(f"{tf}: nichts gemessen.")
            continue

        print(f"{'Regel':12}{'SMA':>6}{'Folds':>7}{'Sharpe~':>9}{'B&H~':>8}"
              f"{'Rend~':>8}{'MaxDD~':>8}{'B&H DD~':>9}{'Trades~':>9}"
              f"{'imMarkt':>9}{'>B&H':>7}{'pos':>7}")
        basis = None
        for (regel, tage), z in sorted(je_fall.items(),
                                       key=lambda kv: (kv[0][0] != "model_only",
                                                       kv[0][0], kv[0][1])):
            s = np.array([x["sharpe"] for x in z])
            dd = np.array([x["max_drawdown"] for x in z])
            bs = np.array([x["bh_sharpe"] for x in z])
            bdd = np.array([x["bh_max_drawdown"] for x in z])
            r = np.array([x["net_return"] for x in z])
            tr = np.array([x["n_trades"] for x in z])
            ex = np.array([x["exposure"] for x in z])
            sma_txt = "--" if regel == "model_only" else str(tage)
            marke = ("  <-- vorregistriert"
                     if regel == PREREGISTERED and tage == VORREGISTRIERT_TAGE
                     else ("  <-- Messlatte" if regel == "model_only" else ""))
            print(f"{regel:12}{sma_txt:>6}{len(z):>7}"
                  f"{np.median(s):>+9.2f}{np.median(bs):>+8.2f}"
                  f"{np.median(r):>+8.1%}{np.median(dd):>8.1%}"
                  f"{np.median(bdd):>9.1%}{np.median(tr):>9.0f}"
                  f"{np.mean(ex):>9.0%}"
                  f"{int((s > bs).sum()):>4}/{len(z):<2}"
                  f"{int((s > 0).sum()):>4}/{len(z):<2}{marke}")
            eintrag = {
                "timeframe": tf, "rule": regel, "sma_days": tage,
                "preregistered": (regel == PREREGISTERED
                                  and tage == VORREGISTRIERT_TAGE),
                "n_folds": len(z),
                "median_sharpe": float(np.median(s)),
                "median_bh_sharpe": float(np.median(bs)),
                "median_net_return": float(np.median(r)),
                "median_max_drawdown": float(np.median(dd)),
                "median_bh_max_drawdown": float(np.median(bdd)),
                "median_n_trades": float(np.median(tr)),
                "mean_exposure": float(np.mean(ex)),
                "folds_better_than_bh": int((s > bs).sum()),
                "folds_positive": int((s > 0).sum()),
                "standard_error_per_fold": se,
                "standard_error_of_median": se / len(z) ** 0.5,
                "folds": z,
            }
            if regel == "model_only":
                basis = eintrag
            alles.append(eintrag)
            # Jede Regel/SMA-Kombination ist eine eigene Hypothese. Wird sie
            # nicht protokolliert, setzt sie die Overfitting-Latte zu tief --
            # genau der Fehler, den 09_multi_tf einmal gemacht hat.
            # Je Fold ein Eintrag, wie im ueberwachten Lauf: 13_overfitting
            # bildet den Median je Variante selbst und filtert Varianten mit
            # zu wenigen Folds.
            for x in z:
                e = ExperimentEntry.from_config(
                    cfg, kind="overlay",
                    n_observations=x["test_bars"],
                    note=(f"{tf}/{regel}/SMA {sma_txt}/{args.kind}/"
                          f"{args.features} h={args.horizon} "
                          f"thr={args.threshold:.2f} "
                          f"Fold {x['fold']}"),
                )
                e.variant = (f"overlay|{cfg.fingerprint()}|{tf}|{regel}"
                             f"|sma{sma_txt}|{args.kind}|{args.features}"
                             f"|h{args.horizon}|thr{args.threshold:.2f}")
                e.sharpe = x["sharpe"]
                e.net_return = x["net_return"]
                e.max_drawdown = x["max_drawdown"]
                e.n_trades = x["n_trades"]
                exp_log.append(e)

        # Gegen die Messlatte, auf identischen Folds und mit Vorzeichentest.
        if basis is not None:
            print(f"\n  Gegen die Messlatte model_only "
                  f"(Median {basis['median_sharpe']:+.2f}, "
                  f"MaxDD {basis['median_max_drawdown']:.1%}, "
                  f"imMarkt {basis['mean_exposure']:.0%}):")
            b_nach_fold = {x["test_start"]: x for x in basis["folds"]}
            for e in alles:
                if e["timeframe"] != tf or e["rule"] == "model_only":
                    continue
                paare = [(b_nach_fold[x["test_start"]], x) for x in e["folds"]
                         if x["test_start"] in b_nach_fold]
                if not paare:
                    continue
                a = [p[0]["sharpe"] for p in paare]
                b = [p[1]["sharpe"] for p in paare]
                vz = sign_test(b, a)
                hoeher, tiefer = vz["a_besser"], vz["b_besser"]
                p = vz["p_a_besser"]
                dd_tiefer = sum(1 for q in paare
                                if q[1]["max_drawdown"] < q[0]["max_drawdown"])
                d = e["median_sharpe"] - basis["median_sharpe"]
                marke = ("  <-- vorregistriert"
                         if e["preregistered"] else "")
                print(f"    {e['rule']:12} SMA {e['sma_days']:>3}d  "
                      f"Sharpe {d:+.2f} "
                      f"({d/e['standard_error_of_median']:+.1f} SE), "
                      f"besser {hoeher}/{len(paare)} (p={p:.3f}), "
                      f"MaxDD tiefer {dd_tiefer}/{len(paare)}{marke}")
                e["vs_baseline"] = {
                    "delta_median_sharpe": d,
                    "delta_in_se": d / e["standard_error_of_median"],
                    "folds_higher": hoeher, "folds_lower": tiefer,
                    "sign_test_p": p,
                    "folds_drawdown_lower": dd_tiefer,
                    "n_pairs": len(paare),
                }

    if not alles:
        print("Nichts gemessen.")
        return 1
    ziel_pfad = Path(args.out) if args.out else (
        ROOT / base.run.artifacts_dir / "reports" / "overlay.json")
    ziel_pfad.parent.mkdir(parents=True, exist_ok=True)
    ziel_pfad.write_text(json.dumps(alles, indent=2) + "\n")
    print(f"\nBericht: {ziel_pfad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
