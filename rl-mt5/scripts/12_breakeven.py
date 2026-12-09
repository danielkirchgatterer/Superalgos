#!/usr/bin/env python3
"""Welche Trefferquote muesste eine Strategie haben, um die Kosten zu decken?

    python scripts/12_breakeven.py --timeframe H1 H4 D1
    python scripts/12_breakeven.py --profile tickmill tickmill_relativ

Ein Trade gewinnt oder verliert im Mittel ``m`` -- die mittlere absolute
Bewegung ueber den Haltehorizont -- und kostet ``k`` je Round-Trip, beides
als Anteil des Nominals. Der Erwartungswert ist ``m*(2p-1) - k`` und damit
null bei

    p* = 0.5 + k / (2*m)

Diese Zahl ist die Latte, an der jede Messung zu lesen ist. Sie sinkt mit
dem Horizont, weil ``m`` mit der Wurzel der Zeit waechst und ``k`` nicht.

Zwei Warnungen:

1. Die ROC-AUC ist nicht die Trefferquote. Sie ist die Rangwahrscheinlichkeit,
   dass ein Aufwaertsfall hoeher bewertet wird als ein Abwaertsfall. Bei
   symmetrischen Verteilungen liegen beide nah beieinander, aber die
   Gleichsetzung ist ein Naeherungsschritt. Diese Tabelle sagt, wo sich
   Messen lohnt -- sie ist kein Ergebnis.

2. ``k`` haengt beim Profil ``tickmill`` vom Kurs ab, weil der Spread als
   fester USD-Betrag quotiert ist. Ueber den Kursbereich der Datenreihe
   (4.000 bis 120.000) schwankt er um den Faktor 15. Deshalb wird er hier je
   Bar gerechnet und gemittelt, nicht aus einem Durchschnittskurs. Das
   Profil ``tickmill_relativ`` rechnet ihn als Anteil des Kurses und ist
   ueber den Zeitraum das plausiblere Modell; am heutigen Kurs sind beide
   identisch.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from rlmt5.config import Config
from rlmt5.costs import CostModel
from rlmt5.data import load_parquet, parquet_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="*", default=["H1", "H4", "D1"])
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 6, 24, 48, 96])
    ap.add_argument("--profile", nargs="*", default=["tickmill", "tickmill_relativ"])
    ap.add_argument("--lots", type=float, default=0.10)
    args = ap.parse_args()

    base = Config.load(args.config)
    data_dir = ROOT / base.data.cache_dir

    print("=" * 92)
    print("Kostenhuerde: noetige Trefferquote p* = 0.5 + k / (2m)")
    print("k = Round-Trip-Kosten, m = mittlere absolute Bewegung, beides in "
          "Prozent des Nominals")
    print("=" * 92)

    for prof in args.profile:
        cfg0 = base.with_overrides({"costs": {"profile": prof}})
        cm = CostModel(cfg0.cost_profile)
        print(f"\n### Profil {prof}")
        print(f"{'TF':<5}{'Kurs Median':>13}{'k %':>9}{'k min %':>9}{'k max %':>9}"
              f"{'  Horizont':>11}{'m %':>8}{'p* %':>8}")
        for tf in args.timeframe:
            pfad = parquet_path(data_dir, base.data.symbol, tf, base.data.source)
            if not pfad.exists():
                print(f"{tf:<5}  keine Kursdaten")
                continue
            df = load_parquet(pfad)
            px = df["close"].to_numpy(np.float64)
            lc = np.log(px)
            # Kosten je Bar: ein Round-Trip ist zweimal transaction_cost.
            k = np.array([cm.transaction_cost(args.lots, float(p)).total
                          for p in px]) * 2.0 / (args.lots * px) * 100.0
            k_m, k_lo, k_hi = k.mean(), k.min(), k.max()
            erste = True
            for h in args.horizons:
                if h >= len(lc):
                    continue
                m = np.abs(lc[h:] - lc[:-h]).mean() * 100.0
                p_stern = 50.0 + k_m / (2.0 * m) * 100.0
                kopf = (f"{tf:<5}{np.median(px):>13,.0f}{k_m:>9.4f}"
                        f"{k_lo:>9.4f}{k_hi:>9.4f}") if erste else " " * 45
                print(f"{kopf}{h:>9} Bar{m:>8.2f}{p_stern:>8.1f}")
                erste = False
    print()
    print("Lesehilfe: liegt die gemessene Trefferquote unter p*, verliert die")
    print("Strategie nach Kosten, auch wenn sie haeufiger richtig als falsch")
    print("liegt. Genau das war der Befund des H1-Setups mit Horizont 1 Bar.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
