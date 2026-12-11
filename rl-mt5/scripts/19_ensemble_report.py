#!/usr/bin/env python3
"""Auswertung: Seed-Ensemble gegen Seed-Auswahl.

Vergleicht je Fold die beiden Messungen aus DEMSELBEN Training:

* ``agent``          - Seed mit der hoechsten Validierungs-Sharpe
* ``agent_ensemble`` - mean_prob ueber alle Seeds, ohne Auswahl

Die vorregistrierten Kennzahlen und das Erfolgskriterium stehen in
``docs/RESULTS.md``; dieses Skript rechnet sie aus und sagt, ob das
Kriterium erfuellt ist.

    python scripts/19_ensemble_report.py artifacts/reports/walkforward_H1_pnl_ensemble.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5.ensemble import expected_variance_reduction  # noqa: E402
from rlmt5.stats import sign_test  # noqa: E402


def _nachtragen(bericht: dict, folds: list) -> None:
    """Ensemble-Messungen ins Experiment-Protokoll nachtragen.

    Jede Zeile wird als ``(nachgetragen)`` gekennzeichnet, damit im
    Protokoll erkennbar bleibt, dass sie nicht vom Lauf selbst geschrieben
    wurde.
    """
    from rlmt5.config import Config
    from rlmt5.experiment_log import ExperimentEntry, ExperimentLog

    cfg = Config.load(ROOT / "config/config.yaml")
    log = ExperimentLog(ROOT / "artifacts/experiments.jsonl")
    vorhanden = {
        (x.variant_key, x.note) for x in log.entries()
    }
    neu = 0
    for f in folds:
        m = f.get("agent_ensemble") or {}
        if not m:
            continue
        mode = f.get("ensemble_mode", "")
        k = f.get("ensemble_n_models", 0)
        variante = (f"wf|{bericht.get('fingerprint','?')}"
                    f"|{bericht.get('timeframe','?')}"
                    f"|ensemble_{mode}_k{k}|{bericht.get('reward_kind','?')}")
        notiz = (f"Fold {f.get('number')} Test "
                 f"{str(f.get('test_start',''))[:10]}.."
                 f"{str(f.get('test_end',''))[:10]} "
                 f"Ensemble {mode} k={k} (nachgetragen)")
        if (variante, notiz) in vorhanden:
            continue
        en = ExperimentEntry.from_config(
            cfg, kind="walkforward", seed=None,
            n_observations=f.get("test_bars"), note=notiz)
        en.variant = variante
        en.sharpe = m.get("sharpe")
        en.net_return = m.get("net_return")
        en.max_drawdown = m.get("max_drawdown")
        en.n_trades = m.get("n_trades")
        log.append(en)
        neu += 1
    print(f"\nIns Experiment-Protokoll nachgetragen: {neu} Ensemble-Messungen "
          f"(als '(nachgetragen)' gekennzeichnet).")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", help="Walk-Forward-Bericht mit agent_ensemble")
    ap.add_argument("--log-missing", action="store_true",
                    help="Fehlende Ensemble-Eintraege ins Experiment-Protokoll "
                         "nachtragen. Noetig fuer Berichte, die vor der "
                         "Protokoll-Erweiterung erzeugt wurden: das Ensemble "
                         "ist eine ZWEITE Messung je Testfenster und muss "
                         "gezaehlt werden, sonst faellt die Overfitting-Latte "
                         "zu tief aus.")
    args = ap.parse_args()

    e = json.load(open(args.report))
    e = e[0] if isinstance(e, list) else e
    folds = e.get("folds", [])

    auswahl, ensemble, bh, nummern = [], [], [], []
    for f in folds:
        a = f.get("agent", {}).get("sharpe")
        n = f.get("agent_ensemble", {}).get("sharpe")
        if a is None or n is None:
            continue
        if not (np.isfinite(a) and np.isfinite(n)):
            continue
        auswahl.append(float(a))
        ensemble.append(float(n))
        bh.append(float(f.get("buy_hold", {}).get("sharpe", np.nan)))
        nummern.append(f.get("number"))

    if not auswahl:
        print("Kein Fold mit beiden Messungen. Lief der Bericht mit >1 Seed "
              "und evaluation.ensemble_mode != ''?")
        return 1

    a = np.array(auswahl); n = np.array(ensemble); b = np.array(bh)
    k = folds[0].get("ensemble_n_models", 0)
    tf = e.get("timeframe", "?")
    bpy = e.get("bars_per_year")
    testbars = folds[0].get("test_bars")
    se_fenster = (np.sqrt(bpy / testbars) if bpy and testbars else float("nan"))
    se_median = se_fenster / np.sqrt(len(a))

    print(f"Bericht      {Path(args.report).name}")
    print(f"TF {tf}   Folds {len(a)}   Modelle je Ensemble {k}")
    print(f"SE je Fenster {se_fenster:.2f}   SE des Medians {se_median:.2f}")

    print(f"\n{'Fold':>4}  {'Auswahl':>9}  {'Ensemble':>9}  "
          f"{'Diff':>7}  {'B&H':>7}")
    for i in range(len(a)):
        print(f"{nummern[i]:>4}  {a[i]:+9.2f}  {n[i]:+9.2f}  "
              f"{n[i]-a[i]:+7.2f}  {b[i]:+7.2f}")

    print(f"\n{'':20s} {'Auswahl':>9}  {'Ensemble':>9}")
    for name, fn in (("Median", np.median), ("Mittel", np.mean),
                     ("Streuung (std)", np.std), ("Minimum", np.min),
                     ("Maximum", np.max)):
        print(f"{name:20s} {fn(a):+9.2f}  {fn(n):+9.2f}")
    print(f"{'> B&H':20s} {int((a>b).sum()):>6d}/{len(a)}  "
          f"{int((n>b).sum()):>8d}/{len(n)}")
    print(f"{'positiv':20s} {int((a>0).sum()):>6d}/{len(a)}  "
          f"{int((n>0).sum()):>8d}/{len(n)}")

    vz = sign_test(n, a)
    print(f"\nVorzeichentest Ensemble gegen Auswahl, gepaart ueber {len(a)} Folds:")
    print(f"  Ensemble besser in {vz['a_besser']}/{vz['n_paare']}  "
          f"(p = {vz['p_a_besser']:.3f}), Auswahl besser in "
          f"{vz['b_besser']}  (p = {vz['p_b_besser']:.3f})")

    d_median = float(np.median(n) - np.median(a))
    f_streuung = float(np.std(n) / np.std(a)) if np.std(a) > 0 else float("nan")
    print(f"\nMedian-Differenz  {d_median:+.2f}  "
          f"({d_median/se_median:+.1f} SE des Medians)")
    print(f"Streuungsfaktor   {f_streuung:.3f}")
    for anteil in (0.3, 0.5, 0.7):
        print(f"  erwartet bei {anteil:.0%} gemeinsamer Varianz, k={k}: "
              f"{expected_variance_reduction(k, anteil):.3f}")

    if args.log_missing:
        _nachtragen(e, folds)

    # Vorregistriertes Kriterium
    med_ok = np.median(n) >= np.median(a)
    str_ok = f_streuung < 1.0
    print("\nVorregistriertes Kriterium (beides noetig):")
    print(f"  Median nicht niedriger : {'ja' if med_ok else 'NEIN'}")
    print(f"  Streuung niedriger     : {'ja' if str_ok else 'NEIN'}")
    print(f"  => {'ERFUELLT' if (med_ok and str_ok) else 'NICHT ERFUELLT'}")
    if med_ok and str_ok and abs(d_median) < 1.2 * se_median:
        print("  Hinweis: der Medianunterschied liegt unter 1,2 SE und ist "
              "fuer sich nicht von Rauschen zu unterscheiden.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
