#!/usr/bin/env python3
"""PPO gegen die ueberwachte Messlatte, auf denselben Folds.

Warum das ein eigenes Skript braucht: die beiden Berichte entstehen in
verschiedenen Laeufen, und ihre Fold-Nummern bedeuten nicht dasselbe. Der
Purge ist der Warmup, und der haengt am Merkmalssatz (128 Bars bei v1, 382
bei allen zwanzig). Ein Vergleich "Median gegen Median" zwischen zwei
Berichten mit verschiedenem Purge vergleicht verschiedene Fenster und
verschiedene Benchmarks -- das sieht wie ein Ergebnis aus und ist keines.

Dieses Skript ordnet die Folds ueber die Zeitstempel ihrer Testfenster
einander zu und rechnet nur auf den Paaren, die in beiden Berichten
vorkommen. Dann ist der Vergleich paarweise, und der Vorzeichentest gilt.

    python scripts/15_ppo_vs_supervised.py \\
        --ppo artifacts/reports/walkforward_H1_pnl_v2mh6rel.json \\
        --supervised artifacts/reports/supervised_tickmill_relativ_H1_beide_boosting_h6_mh6h.json

Ohne --threshold wird die Schwelle mit dem besten Median genommen; das ist
bequem, aber es ist eine Auswahl, und das Skript sagt es dazu.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5.stats import binom_tail_ge, sign_test  # noqa: E402


def _schluessel(start: str, end: str) -> tuple[str, str]:
    """Testfenster als Schluessel. Zeitstempel, nicht Fold-Nummer."""
    return (str(start)[:19], str(end)[:19])


def ppo_folds(pfad: Path) -> dict:
    d = json.loads(pfad.read_text(encoding="utf-8"))
    raus = {}
    for f in d["folds"]:
        k = _schluessel(f["test_start"], f["test_end"])
        raus[k] = {
            "sharpe": float(f["agent"]["sharpe"]),
            "rendite": float(f["agent"]["net_return"]),
            "trades": int(f["agent"]["n_trades"]),
            "bh_sharpe": float(f["buy_hold"]["sharpe"]),
            "nummer": int(f["number"]),
        }
    return {"folds": raus, "meta": {
        "reward": d.get("reward_kind"), "profil": d.get("cost_profile"),
        "schritte": d.get("total_timesteps"), "seeds": d.get("seeds"),
        "fingerprint": d.get("fingerprint"),
    }}


def sup_folds(pfad: Path, schwelle: float | None) -> tuple[dict, dict]:
    eintraege = json.loads(pfad.read_text(encoding="utf-8"))
    if not isinstance(eintraege, list) or not eintraege:
        raise SystemExit(f"{pfad.name}: unerwartetes Format")
    if schwelle is None:
        gewaehlt = max(eintraege, key=lambda e: e["sharpe_median"])
    else:
        passend = [e for e in eintraege
                   if abs(float(e["threshold"]) - schwelle) < 1e-9]
        if not passend:
            vorhanden = ", ".join(str(e["threshold"]) for e in eintraege)
            raise SystemExit(f"Schwelle {schwelle} nicht im Bericht. "
                             f"Vorhanden: {vorhanden}")
        gewaehlt = passend[0]

    raus = {}
    for f in gewaehlt["folds"]:
        if "test_start" not in f:
            raise SystemExit(
                f"{pfad.name} hat keine Zeitstempel je Fold. Der Bericht ist "
                "vor dem Feld entstanden -- scripts/11_supervised_baseline.py "
                "fuer diese Konfiguration neu laufen lassen. Eine Zuordnung "
                "ueber Fold-Nummern waere falsch, weil der Purge die "
                "Nummerierung verschiebt."
            )
        k = _schluessel(f["test_start"], f["test_end"])
        raus[k] = {
            "sharpe": float(f["sharpe"]),
            "rendite": float(f["net_return"]),
            "trades": int(f["n_trades"]),
            "bh_sharpe": float(f["bh_sharpe"]),
            "nummer": int(f["fold"]),
        }
    meta = {k: gewaehlt.get(k) for k in
            ("threshold", "features", "model", "horizon", "min_holding",
             "n_folds", "train_auc_median")}
    meta["auswahl"] = "bester Median" if schwelle is None else "vorgegeben"
    meta["schwellen_im_bericht"] = [e["threshold"] for e in eintraege]
    return raus, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ppo", required=True, type=Path)
    ap.add_argument("--supervised", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=None,
                    help="Schwelle im ueberwachten Bericht; ohne Angabe die "
                         "mit dem besten Median (eine Auswahl)")
    args = ap.parse_args()

    p = ppo_folds(args.ppo)
    s, s_meta = sup_folds(args.supervised, args.threshold)

    gemeinsam = sorted(set(p["folds"]) & set(s))
    nur_ppo = len(p["folds"]) - len(gemeinsam)
    nur_sup = len(s) - len(gemeinsam)

    print("=" * 104)
    print("PPO gegen die ueberwachte Messlatte, paarweise auf denselben Testfenstern")
    print("=" * 104)
    print(f"  PPO          {args.ppo.name}")
    print(f"               Reward {p['meta']['reward']}  Profil {p['meta']['profil']}  "
          f"Schritte {p['meta']['schritte']}  Seeds {p['meta']['seeds']}")
    print(f"  Ueberwacht   {args.supervised.name}")
    print(f"               Schwelle {s_meta['threshold']} ({s_meta['auswahl']}, "
          f"im Bericht: {s_meta['schwellen_im_bericht']})  "
          f"Modell {s_meta['model']}  Horizont {s_meta['horizon']}  "
          f"Features {s_meta['features']}")
    print(f"  Folds        {len(gemeinsam)} gemeinsam "
          f"(nur im PPO-Bericht: {nur_ppo}, nur im ueberwachten: {nur_sup})")
    if not gemeinsam:
        print("\nKeine gemeinsamen Testfenster. Die beiden Laeufe sind nicht "
              "vergleichbar -- vermutlich verschiedener Merkmalssatz und damit "
              "verschiedener Purge.")
        return 1
    if nur_ppo or nur_sup:
        print("  Hinweis      Nur die gemeinsamen Folds gehen in die Zahlen "
              "unten ein. Mediane aus den Berichten selbst sind nicht "
              "vergleichbar, wenn die Foldzahl abweicht.")
    print("-" * 104)
    print(f"{'Testfenster':<42} {'PPO':>8} {'Ueberw.':>9} {'B&H':>8} "
          f"{'PPO Rend':>10} {'Ue. Rend':>10} {'Trades P/U':>12}")
    print("-" * 104)

    pv, sv, bv = [], [], []
    for k in gemeinsam:
        a, b = p["folds"][k], s[k]
        assert abs(a["bh_sharpe"] - b["bh_sharpe"]) < 1e-6, (
            f"Buy-and-Hold weicht auf {k} ab ({a['bh_sharpe']:.4f} gegen "
            f"{b['bh_sharpe']:.4f}) -- dasselbe Fenster, andere Kosten? "
            "Dann sind die Agentenwerte auch nicht vergleichbar."
        )
        pv.append(a["sharpe"]); sv.append(b["sharpe"]); bv.append(a["bh_sharpe"])
        fenster = f"{k[0][:16]}..{k[1][5:16]}"
        print(f"{fenster:<42} {a['sharpe']:>+8.2f} {b['sharpe']:>+9.2f} "
              f"{a['bh_sharpe']:>+8.2f} {a['rendite']*100:>+9.2f} % "
              f"{b['rendite']*100:>+9.2f} % {a['trades']:>5d}/{b['trades']:<5d}")

    pv, sv, bv = np.array(pv), np.array(sv), np.array(bv)
    n = len(pv)
    print("-" * 104)
    print(f"{'Median':<42} {np.median(pv):>+8.2f} {np.median(sv):>+9.2f} "
          f"{np.median(bv):>+8.2f}")
    print(f"{'Streuung':<42} {pv.std(ddof=1):>8.2f} {sv.std(ddof=1):>9.2f} "
          f"{bv.std(ddof=1):>8.2f}")
    print(f"{'Standardfehler des Medians':<42} "
          f"{pv.std(ddof=1)/np.sqrt(n):>8.2f} {sv.std(ddof=1)/np.sqrt(n):>9.2f}")

    t = sign_test(sv, pv)
    print()
    print("Vorzeichentest auf den paarweisen Differenzen (ueberwacht minus PPO):")
    print(f"  ueberwacht besser in {t['a_besser']} von {n} Folds, "
          f"PPO besser in {t['b_besser']}, Bindungen {t['bindungen']}")
    print(f"  p (ueberwacht besser) = {t['p_a_besser']:.4f}   "
          f"p (PPO besser) = {t['p_b_besser']:.4f}")

    pb = int(np.sum(pv > bv)); sb = int(np.sum(sv > bv))
    print()
    print("Gegen Buy-and-Hold auf demselben Fenster:")
    print(f"  PPO        besser in {pb}/{n}  (p = {binom_tail_ge(pb, n):.4f})")
    print(f"  ueberwacht besser in {sb}/{n}  (p = {binom_tail_ge(sb, n):.4f})")

    print()
    print("Lesehilfe:")
    print("  Ein p ueber 0,05 heisst: der Unterschied ist mit Muenzwurf")
    print("  vereinbar. Bei einem Dutzend Folds ist das die Regel, nicht die")
    print("  Ausnahme -- der Standardfehler der annualisierten Sharpe liegt je")
    print("  Fold bei etwa 2,0 und sinkt nur mit der Wurzel aus der Foldzahl.")
    print("  Die Schwelle des ueberwachten Laufs wurde aus mehreren gewaehlt;")
    print("  das verschiebt den Vergleich zu seinen Gunsten.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
