#!/usr/bin/env python3
"""Wie viele Varianten wurden geprueft, und haelt der beste Wert das aus?

    python scripts/13_overfitting_report.py
    python scripts/13_overfitting_report.py --kind supervised

Wer lange genug sucht, findet einen Gewinner. Dieses Skript macht aus dieser
Binsenwahrheit eine Zahl: es liest das Experiment-Protokoll, gruppiert die
Laeufe nach Variante (Seeds zaehlen nicht als eigene Variante, Wiederholungen
derselben Hypothese sind keine neuen Hypothesen), und rechnet

  * die Streuung der Variantenergebnisse,
  * die erwartete Maximal-Sharpe bei so vielen nutzlosen Varianten,
  * die deflationierte Sharpe-Ratio des besten Werts.

Zwei Groessen sind zu unterscheiden, und ihre Verwechslung ist der haeufigste
Fehler in solchen Rechnungen:

  * Die Sharpe eines einzelnen Folds hat bei 90 Tagen Testfenster einen
    Standardfehler von etwa +/-2,0 -- unabhaengig vom Timeframe, weil die
    Fenster in Kalenderzeit definiert sind.
  * Der Median ueber N Folds hat einen Standardfehler von etwa 2,0/sqrt(N).
    Bei 24 Folds sind das +/-0,42.

Die Latte fuer den Median ist also viel niedriger als die fuer einen
Einzelfold. Wer die Einzelfold-Streuung auf einen Median anwendet, haelt jedes
Ergebnis fuer Rauschen; wer es umgekehrt macht, haelt Rauschen fuer ein
Ergebnis.
"""
from __future__ import annotations

import re
import argparse
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from rlmt5.config import Config
from rlmt5.experiment_log import (
    dedupe_folds,
    ExperimentLog, deflated_sharpe_ratio, expected_max_sharpe,
)


_FOLD = re.compile(r"\bFold\s+\d+.*$")


def _bezeichnung(es) -> str:
    """Lesbarer Name einer Variante.

    Die Notiz eines Walk-Forward-Eintrags ist "Fold 3 Test ..." -- als
    Variantenname unbrauchbar, weil er den Fold nennt und nicht die
    Hypothese. Bleibt nach dem Abschneiden nichts uebrig, wird der Name aus
    den Feldern gebaut, die die Variante ausmachen.
    """
    rest = _FOLD.sub("", es[0].note).strip(" -")
    if rest:
        return rest
    e = es[0]
    # Der Fingerprint muss mit: Merkmalssatz und Mindesthaltedauer stehen
    # nicht in der Notiz, gehen aber in ihn ein. Ohne ihn tragen zwei
    # verschiedene PPO-Varianten denselben Namen.
    teile = [str(e.timeframe), f"reward={e.reward_kind}",
             f"profil={e.cost_profile}", f"fp={e.fingerprint[:8]}"]
    return "PPO " + " ".join(t for t in teile if t and t != "None")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--kind", default=None,
                    help="walkforward | supervised | oos; weglassen fuer alles")
    ap.add_argument("--extra-variants", type=int, default=0,
                    help="Varianten, die geprueft aber nicht protokolliert "
                         "wurden. Ehrlich mitzaehlen, auch wenn es die Latte "
                         "hebt -- sie wurden geprueft.")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--min-folds", type=int, default=2,
                    help="Varianten mit weniger Messungen werden nicht in die "
                         "Rangliste und nicht in die Latte genommen. Ein "
                         "Trainingslauf protokolliert einen einzelnen "
                         "Validierungswert; der ist kein Walk-Forward-Median "
                         "und darf nicht mit einem verglichen werden.")
    args = ap.parse_args()

    base = Config.load(args.config)
    log = ExperimentLog(ROOT / base.run.artifacts_dir / "experiments.jsonl")
    eintraege = [e for e in log.entries(kind=args.kind) if e.sharpe is not None]
    if not eintraege:
        print("Keine protokollierten Laeufe mit Sharpe gefunden.")
        return 1

    # Ein Probelauf mit wenigen Folds und der spaetere vollstaendige Lauf
    # teilen denselben Variantenschluessel: ohne Entdoppelung zaehlen die
    # ersten Folds zweimal und verschieben den Median.
    eintraege, doppelt = dedupe_folds(eintraege)

    nach_variante: dict[str, list] = defaultdict(list)
    for e in eintraege:
        nach_variante[e.variant_key].append(e)

    zeilen = []
    for key, es in nach_variante.items():
        s = np.array([e.sharpe for e in es], dtype=float)
        nobs = [e.n_observations for e in es if e.n_observations]
        zeilen.append({
            "key": key,
            "note": _bezeichnung(es),
            "kind": es[0].kind,
            "n_folds": len(s),
            "median": float(np.median(s)),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)) if len(s) > 1 else float("nan"),
            "n_obs": int(np.median(nobs)) if nobs else 0,
        })
    zeilen.sort(key=lambda z: -z["median"])
    einzeln = [z for z in zeilen if z["n_folds"] < args.min_folds]
    zeilen = [z for z in zeilen if z["n_folds"] >= args.min_folds]
    if not zeilen:
        print(f"Keine Variante mit mindestens {args.min_folds} Messungen.")
        return 1

    n_prot = len(zeilen)
    n_gesamt = n_prot + args.extra_variants

    print("=" * 100)
    print("Overfitting-Bilanz")
    print("=" * 100)
    print(f"Protokollierte Laeufe          {len(eintraege)}")
    if doppelt:
        print(f"Doppelte Messungen entfernt    {doppelt}"
              f"  -- gleiche Variante und Foldnummer, z. B. Probelauf und "
              f"vollstaendiger Lauf")
    print(f"Protokollierte Varianten       {n_prot}")
    if einzeln:
        print(f"Ausgelassen (unter {args.min_folds} Messungen)  {len(einzeln)}"
              f"  -- einzelne Validierungswerte, keine Fold-Mediane")
    if args.extra_variants:
        print(f"Nicht protokolliert, gezaehlt  {args.extra_variants}")
    print(f"Varianten insgesamt            {n_gesamt}")

    print(f"\nDie {min(args.top, len(zeilen))} besten Varianten nach Median-Sharpe:")
    print(f"{'Median':>8}{'Mittel':>8}{'Streuung':>10}{'Folds':>7}  Variante")
    for z in zeilen[:args.top]:
        print(f"{z['median']:>+8.2f}{z['mean']:>+8.2f}{z['std']:>10.2f}"
              f"{z['n_folds']:>7}  {z['note'][:60]}")

    beste = zeilen[0]
    mediane = np.array([z["median"] for z in zeilen], dtype=float)
    var_medians = float(mediane.var(ddof=1)) if len(mediane) > 1 else 0.0

    print("\n" + "-" * 100)
    print("Die Latte, gerechnet auf der Streuung der Variantenmediane")
    print("-" * 100)
    print(f"Streuung der Mediane ueber {len(mediane)} Varianten  "
          f"{math.sqrt(var_medians):.3f}")
    latte = expected_max_sharpe(n_gesamt, var_medians)
    print(f"Erwartete Maximal-Sharpe bei {n_gesamt} nutzlosen Varianten  {latte:+.3f}")
    print(f"Bester gemessener Median                                    "
          f"{beste['median']:+.3f}")
    if beste["median"] > latte:
        print(f"  -> liegt UEBER der Latte, um {beste['median'] - latte:+.3f}.")
    else:
        print(f"  -> liegt UNTER der Latte. Mit der Zahl der Versuche erklaerbar.")

    bpy = base.resolved.bars_per_year
    per_bar = beste["median"] / math.sqrt(bpy) if bpy > 0 else 0.0
    nobs = beste["n_obs"] * beste["n_folds"] or 1
    dsr = deflated_sharpe_ratio(
        per_bar, n_trials=n_gesamt, n_observations=nobs,
        sharpe_variance=var_medians / bpy if bpy > 0 else var_medians,
    )
    print(f"\nDeflationierte Sharpe-Ratio  {dsr:.3f}   "
          f"(ueber 0,95 heisst: nicht mit Mehrfachtestung erklaerbar)")
    print(f"  gerechnet auf {nobs:,} Beobachtungen, Sharpe je Bar {per_bar:.5f}")

    print("\n" + "-" * 100)
    print("Was diese Zahl nicht leistet")
    print("-" * 100)
    print("Sie korrigiert fuer die Zahl der Versuche, nicht fuer Annahmen im")
    print("Kostenmodell, nicht fuer die Wahl des Zeitraums und nicht dafuer,")
    print("dass alle Varianten auf denselben Daten gemessen wurden. Der")
    print("gesperrte Out-of-Sample-Block bleibt der einzige Test, der keine")
    print("dieser Korrekturen braucht -- und er ist einmal verwendbar.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
