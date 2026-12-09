#!/usr/bin/env python3
"""Tragen die Features ueberhaupt Vorhersagekraft? Ein Vortest vor dem RL.

    python scripts/10_signal_check.py --timeframe H1
    python scripts/10_signal_check.py --timeframe H1 H4 D1 --horizons 1 6 24

PPO auf 24 Folds zu trainieren kostet Stunden. Dieser Test kostet Minuten
und beantwortet die Vorfrage: steckt in den Features Information ueber die
Richtung der naechsten Bars? Wenn nicht, kann kein Lernverfahren etwas
daraus machen -- dann ist mehr Training nur mehr Rechenzeit.

Vorgehen: dieselben Walk-Forward-Fenster wie im RL, dieselbe strikte
Trennung. Auf dem Trainingsfenster wird ein Modell auf das Vorzeichen des
Returns ueber ``h`` Bars gefittet, auf dem Testfenster genau einmal
gemessen. Kennzahl ist die ROC-AUC: 0.50 heisst kein Signal, 0.55 waere
fuer Finanzdaten schon viel.

Zwei Modelle, weil sie verschiedene Fragen beantworten:
  * Logistische Regression -- findet lineare Zusammenhaenge, ueberfittet
    kaum, ist die konservative Untergrenze.
  * Gradient Boosting -- findet auch nichtlineare und Wechselwirkungen,
    ueberfittet leichter; die Luecke zwischen beiden ist informativ.

Wichtig: eine AUC ueber 0.50 heisst noch nicht, dass sich damit Geld
verdienen laesst. Der Spread frisst bei Tickmill rund 0.05 Prozent je
Round-Trip; die Richtung muss nicht nur stimmen, sondern weit genug
treffen. Dieser Test sagt nur, ob ueberhaupt etwas da ist, das ein
RL-Agent finden koennte.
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

from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.features import FeatureScaler, active_features, compute_features
from rlmt5.splits import walk_forward_folds

V2_SET = {
    "returns_multibar": True, "trend_slope": True, "vol_ratio": True,
    "atr_regime": True, "range_position": True, "time_of_day": True,
    "day_of_week": True,
}


def _saetze(welche: list[str]) -> dict[str, dict]:
    aus = {k: False for k in V2_SET}
    raus = {}
    if "v1" in welche:
        raus["v1 (10 Standard)"] = dict(aus)
    if "v2" in welche:
        # Nur der zweite Satz: der erste wird abgeschaltet, um zu sehen, ob
        # die Neuen allein etwas tragen.
        nur_v2 = dict(V2_SET)
        nur_v2.update({
            "log_return": False, "atr_normalized_range": False,
            "atr_normalized_body": False, "atr_normalized_close_dist": False,
            "rsi": False, "macd": False, "bollinger_width": False,
            "volume_zscore": False, "atr_relative": False,
        })
        raus["v2 (10 neue)"] = nur_v2
    if "beide" in welche:
        raus["v1+v2 (20)"] = dict(V2_SET)
    return raus


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="*", default=["H1"])
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 6, 24],
                    help="Vorhersagehorizont in Bars")
    ap.add_argument("--sets", nargs="*", default=["v1", "v2", "beide"],
                    choices=["v1", "v2", "beide"])
    ap.add_argument("--max-folds", type=int, default=8)
    ap.add_argument("--min-train", type=int, default=500,
                    help="Mindestzeilen je Trainingsfenster. D1 hat bei "
                         "18 Monaten Training nur rund 540 Bars und faellt "
                         "mit dem Standardwert strukturell heraus.")
    ap.add_argument("--min-test", type=int, default=200,
                    help="Mindestzeilen je Testfenster")
    ap.add_argument("--max-train", type=int, default=40000,
                    help="Zeilen je Trainingsfenster (Deckel gegen Laufzeit)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    base = Config.load(args.config)
    data_dir = ROOT / base.data.cache_dir
    saetze = _saetze(args.sets)

    print("=" * 104)
    print("Signaltest: steckt in den Features Information ueber die Richtung?")
    print("Kennzahl ROC-AUC auf dem Testfenster. 0.500 = kein Signal.")
    print("=" * 104)

    alles: list[dict] = []
    for tf in args.timeframe:
        pfad = parquet_path(data_dir, base.data.symbol, tf, base.data.source)
        if not pfad.exists():
            print(f"\n{tf}: keine Kursdaten. Uebersprungen.")
            continue
        df = load_parquet(pfad)
        cfg_tf = base.with_overrides({"timeframe": tf})
        folds = walk_forward_folds(len(df), cfg_tf)[:args.max_folds]
        if not folds:
            print(f"\n{tf}: keine Folds moeglich.")
            continue

        print(f"\n{'#' * 104}")
        print(f"# {tf}   {len(df):,} Bars, {len(folds)} Folds")
        print(f"{'#' * 104}")
        print(f"{'Satz':<18}{'Horiz.':>7}{'Modell':>10}"
              f"{'AUC Median':>12}{'AUC min':>10}{'AUC max':>10}"
              f"{'> 0.50':>9}{'Spalten':>9}")

        for name, satz in saetze.items():
            cfg = base.with_overrides({"timeframe": tf, "features": {"set": satz}})
            spalten = active_features(cfg.features.set)
            if not spalten:
                continue
            feats_voll = compute_features(df, cfg.resolved.features,
                                          cfg.features.set)
            X_voll = feats_voll.to_numpy(np.float64)
            log_c = np.log(df["close"].to_numpy(np.float64))

            for h in args.horizons:
                # Ziel: Vorzeichen des Returns von Close(i) auf Close(i+h).
                # Entscheidung auf Bar i, Wirkung ab i+1 -- dieselbe Regel
                # wie im Environment.
                ziel_roh = np.concatenate((log_c[h:], np.full(h, np.nan))) - log_c
                y_voll = (ziel_roh > 0.0).astype(np.int8)
                gueltig_ziel = np.isfinite(ziel_roh)

                for modell_name in ("logreg", "boosting"):
                    aucs = []
                    for fold in folds:
                        tr = slice(fold.train.start, fold.train.end)
                        # Die letzten h Bars des Trainingsfensters haben ihr
                        # Ziel im Validierungsfenster -- abschneiden, sonst
                        # ist es Leakage.
                        tr_ende = fold.train.end - h
                        if tr_ende <= fold.train.start:
                            continue
                        tr = slice(fold.train.start, tr_ende)
                        te = slice(fold.test.start, fold.test.end - h)

                        Xtr, ytr = X_voll[tr], y_voll[tr]
                        mtr = np.isfinite(Xtr).all(axis=1) & gueltig_ziel[tr]
                        Xte, yte = X_voll[te], y_voll[te]
                        mte = np.isfinite(Xte).all(axis=1) & gueltig_ziel[te]
                        if mtr.sum() < args.min_train or mte.sum() < args.min_test:
                            continue
                        Xtr, ytr = Xtr[mtr], ytr[mtr]
                        Xte, yte = Xte[mte], yte[mte]
                        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                            continue
                        if len(Xtr) > args.max_train:
                            Xtr = Xtr[-args.max_train:]
                            ytr = ytr[-args.max_train:]

                        # Skalierung nur auf dem Trainingsfenster, wie im RL.
                        import pandas as pd
                        sc = FeatureScaler.fit(
                            pd.DataFrame(Xtr, columns=spalten),
                            kind=cfg.features.scaler.kind,
                            clip_sigma=cfg.features.clip.sigma
                            if cfg.features.clip.enabled else None,
                        )
                        Xtr_s = sc.transform(pd.DataFrame(Xtr, columns=spalten)).to_numpy()
                        Xte_s = sc.transform(pd.DataFrame(Xte, columns=spalten)).to_numpy()

                        if modell_name == "logreg":
                            m = LogisticRegression(max_iter=400, C=0.1)
                        else:
                            m = HistGradientBoostingClassifier(
                                max_iter=120, max_depth=4, learning_rate=0.06,
                                random_state=42,
                            )
                        m.fit(Xtr_s, ytr)
                        p = m.predict_proba(Xte_s)[:, 1]
                        aucs.append(float(roc_auc_score(yte, p)))

                    if not aucs:
                        continue
                    a = np.array(aucs)
                    print(f"{name:<18}{h:>7}{modell_name:>10}"
                          f"{np.median(a):>12.4f}{a.min():>10.4f}{a.max():>10.4f}"
                          f"{int((a > 0.5).sum()):>6}/{len(a):<2}"
                          f"{len(spalten):>9}")
                    alles.append({
                        "timeframe": tf, "set": name, "horizon": h,
                        "model": modell_name, "auc_median": float(np.median(a)),
                        "auc_min": float(a.min()), "auc_max": float(a.max()),
                        "folds_above_half": int((a > 0.5).sum()),
                        "n_folds": len(a), "n_columns": len(spalten),
                    })

    if not alles:
        print("\nNichts gemessen.")
        return 1

    print("\n" + "=" * 104)
    print("Urteil")
    print("=" * 104)
    beste = max(alles, key=lambda z: z["auc_median"])
    print(f"Beste AUC  {beste['auc_median']:.4f}  "
          f"({beste['timeframe']}, {beste['set']}, Horizont {beste['horizon']}, "
          f"{beste['model']}, {beste['folds_above_half']}/{beste['n_folds']} "
          f"Folds ueber 0.50)")

    # Wie viele der gemessenen Kombinationen liegen ueberhaupt ueber Zufall?
    ueber = [z for z in alles
             if z["folds_above_half"] * 2 > z["n_folds"]
             and z["auc_median"] > 0.5]
    print(f"Kombinationen mit AUC-Median ueber 0.50 in der Mehrheit der "
          f"Folds: {len(ueber)} von {len(alles)}")

    if beste["auc_median"] < 0.505:
        print("\nKein verwertbares Signal. Die Features sagen die Richtung "
              "nicht besser vorher als ein Muenzwurf.")
        print("Ein RL-Agent kann daraus nichts machen -- weder mit mehr "
              "Schritten noch mit mehr Seeds. Wer hier weitertrainiert, "
              "sucht nach einem Gewinner im Rauschen.")
    elif beste["auc_median"] < 0.52:
        print("\nSchwaches Signal. Fuer Finanzdaten nicht ungewoehnlich, aber "
              "zu schwach, um bei 24.90 USD Spread je BTC Geld zu verdienen: "
              "die Richtung muss nicht nur stimmen, sondern weit genug "
              "treffen. Eher ein Hinweis darauf, welche Features und "
              "Horizonte sich lohnen, als ein Freibrief fuer mehr Training.")
    else:
        print("\nMessbares Signal. Das ist die Voraussetzung dafuer, dass "
              "mehr Training etwas bringen kann -- kein Beweis, dass es "
              "nach Kosten reicht.")

    ziel = ROOT / base.run.artifacts_dir / "reports" / "signal_check.json"
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(json.dumps(alles, indent=2), encoding="utf-8")
    print(f"\nBericht: {ziel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
