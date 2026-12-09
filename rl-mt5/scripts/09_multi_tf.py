#!/usr/bin/env python3
"""Derselbe Ablauf ueber mehrere Timeframes, dann der Vergleich.

    # Vorhandene Walk-Forward-Berichte vergleichen, ohne neu zu rechnen:
    python scripts/09_multi_tf.py --reuse

    # Fehlende rechnen (hier klein gehalten, damit es ueberhaupt durchlaeuft):
    python scripts/09_multi_tf.py --timeframes M15 H1 H4 --reward penalized \
        --steps 60000 --seeds 42 --max-folds 6

    # Alles neu, voll:
    python scripts/09_multi_tf.py --force

Der Timeframe ist ein Config-Parameter, nichts weiter. Alles Zeitabhaengige
loest sich aus ihm auf: Episodenlaenge, Walk-Forward-Fenster, Haltedauer,
Purge und die Annualisierung der Kennzahlen. Dieses Skript ist der Beleg
dafuer -- es ruft je Timeframe denselben Code.

Eine Warnung vorweg, die das Skript selbst nicht wegrechnen kann: jeder
zusaetzlich geprueft Timeframe ist eine weitere Variante. Fuenf Timeframes
mal drei Reward-Varianten sind fuenfzehn Versuche, und der beste von
fuenfzehn sieht gut aus, auch wenn alle fuenfzehn nur Rauschen sind. Darum
steht am Ende die deflationierte Sharpe und nicht die beste.

Vergleichbar sind nur Laeufe mit gleichem Budget. Wer Timeframes mit
unterschiedlichen ``--steps`` oder ``--seeds`` mischt, vergleicht
Rechenzeit und nicht Timeframes; das Skript prueft das und sagt es.
"""
from __future__ import annotations

import argparse
import csv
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
from rlmt5.experiment_log import (
    ExperimentEntry, ExperimentLog, overfitting_warning,
)
from rlmt5.splits import walk_forward_folds
from rlmt5.walkforward import run_walk_forward

SPALTEN = [
    "timeframe", "reward", "bars", "bars_per_year", "n_folds",
    "agent_sharpe_median", "agent_sharpe_std", "agent_return_median",
    "buy_hold_sharpe_median", "buy_hold_return_median",
    "folds_positive", "folds_beating_buy_hold", "folds_beating_random_p95",
    "steps", "seeds", "fingerprint",
]


def _lade(bericht: Path) -> dict | None:
    if not bericht.exists():
        return None
    try:
        return json.loads(bericht.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframes", nargs="*", default=None)
    ap.add_argument("--reward", nargs="*", default=None,
                    choices=["pnl", "diff_sharpe", "penalized"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--reuse", action="store_true",
                    help="nur vorhandene Berichte lesen, nichts rechnen")
    ap.add_argument("--force", action="store_true",
                    help="auch vorhandene Berichte neu rechnen")
    ap.add_argument("--tag", default=None,
                    help="Namenszusatz fuer die Berichte. Ohne Tag werden die "
                         "Standardberichte gelesen und geschrieben; ein Lauf "
                         "mit kleinerem Budget gehoert unter einen eigenen "
                         "Tag, sonst ueberschreibt er den vollen Lauf.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("multi_tf")

    base = Config.load(args.config)
    if args.profile:
        base = base.with_overrides({"costs": {"profile": args.profile}})

    tfs = args.timeframes or base.multi_tf.timeframes
    kinds = args.reward or base.multi_tf.reward_kinds
    seeds = args.seeds or base.run.seeds
    steps = args.steps or base.training.total_timesteps
    data_dir = ROOT / base.data.cache_dir
    report_dir = ROOT / base.run.artifacts_dir / "reports"
    suffix = f"_{args.tag}" if args.tag else ""

    def bericht_pfad(tf: str, kind: str) -> Path:
        return report_dir / f"walkforward{suffix}_{tf}_{kind}.json"

    print("=" * 118)
    print(f"Multi-Timeframe-Vergleich   Profil {base.costs.profile}")
    if args.tag:
        print(f"Tag          {args.tag}  (Berichte: walkforward{suffix}_<TF>_<reward>.json)")
    print(f"Timeframes   {', '.join(tfs)}")
    print(f"Rewards      {', '.join(kinds)}")
    if not args.reuse:
        print(f"Budget       {len(seeds)} Seeds x {steps:,} Schritte je Fold")
    print("=" * 118)

    exp_log = ExperimentLog(ROOT / base.run.artifacts_dir / "experiments.jsonl")

    # Erst nachsehen, was es gibt und was fehlt. Rechnen ist teuer; der
    # Nutzer soll vorher wissen, worauf er sich einlaesst.
    offen: list[tuple[str, str]] = []
    vorhanden: list[tuple[str, str, dict]] = []
    fehlende_daten: list[str] = []
    for tf in tfs:
        pfad = parquet_path(data_dir, base.data.symbol, tf, base.data.source)
        if not pfad.exists():
            fehlende_daten.append(tf)
            continue
        for kind in kinds:
            b = _lade(bericht_pfad(tf, kind))
            if b is not None and not args.force:
                vorhanden.append((tf, kind, b))
            else:
                offen.append((tf, kind))

    if fehlende_daten:
        print(f"\nKeine Kursdaten fuer: {', '.join(fehlende_daten)}. "
              f"Mit scripts/01_fetch_data.py holen.")
    if offen and args.reuse:
        print(f"\n{len(offen)} Kombination(en) ohne Bericht, --reuse laesst "
              f"sie aus: "
              + ", ".join(f"{tf}/{k}" for tf, k in offen))
    if not offen and not vorhanden:
        print("\nNichts zu vergleichen.")
        return 1

    # Fehlende rechnen.
    if offen and not args.reuse:
        print(f"\nZu rechnen: {len(offen)} Kombination(en), je bis zu "
              f"{len(seeds)} Seeds x {steps:,} Schritte pro Fold.")
        for tf, kind in offen:
            cfg = base.with_overrides({"timeframe": tf, "reward": {"kind": kind}})
            pfad = parquet_path(data_dir, cfg.data.symbol, tf, cfg.data.source)
            df = load_parquet(pfad)
            folds = walk_forward_folds(len(df), cfg)
            if args.max_folds:
                folds = folds[:args.max_folds]
            if not folds:
                print(f"\n{tf}/{kind}: keine Folds moeglich "
                      f"({len(df):,} Bars, Fenster brauchen mehr). "
                      f"Uebersprungen.")
                continue
            print("\n" + "#" * 118)
            print(f"# {tf} / {kind}   {len(df):,} Bars, {len(folds)} Folds, "
                  f"{cfg.resolved.bars_per_year:,.0f} Bars/Jahr")
            print("#" * 118)
            quality = data_dir / (f"quality_{cfg.data.source}_{cfg.data.symbol}_"
                                  f"{tf}.json")
            rep = run_walk_forward(
                df, cfg, seeds=seeds,
                out_dir=ROOT / cfg.run.artifacts_dir / "models" / "walkforward"
                / kind,
                quality_report=quality if quality.exists() else None,
                total_timesteps=steps, max_folds=args.max_folds,
            )
            rep.to_json(bericht_pfad(tf, kind))
            print(rep.table())
            print("\nUrteil:")
            print(rep.verdict())

            # Ins Experiment-Log, sonst zaehlt der Variantenzaehler diesen
            # Timeframe nicht mit und setzt die erwartete Maximal-Sharpe zu
            # niedrig an. Jede geprueft Kombination ist eine Variante --
            # genau darum geht es bei der Mehrfachtest-Korrektur.
            for fr in rep.folds:
                e = ExperimentEntry.from_config(
                    cfg, kind="walkforward", seed=fr.best_seed,
                    n_observations=fr.test_bars,
                    note=f"{tf}/{kind} Fold {fr.number} Test "
                         f"{fr.test_start[:10]}..{fr.test_end[:10]}",
                )
                e.sharpe = fr.agent.get("sharpe")
                e.net_return = fr.agent.get("net_return")
                e.max_drawdown = fr.agent.get("max_drawdown")
                e.n_trades = fr.agent.get("n_trades")
                exp_log.append(e)

            vorhanden.append((tf, kind, _lade(bericht_pfad(tf, kind))))

    if not vorhanden:
        print("\nKeine Ergebnisse.")
        return 1

    # Vergleich.
    zeilen = []
    for tf, kind, b in vorhanden:
        s = b.get("summary", {})
        cfg = base.with_overrides({"timeframe": tf, "reward": {"kind": kind}})
        pfad = parquet_path(data_dir, cfg.data.symbol, tf, cfg.data.source)
        n_bars = len(load_parquet(pfad)) if pfad.exists() else 0
        folds = b.get("folds", [])
        # Das Budget ist total_timesteps, nicht best_timesteps: letzteres
        # sagt, wann das beste Modell lag, und schwankt mit dem Early
        # Stopping. Aeltere Berichte ohne das Feld melden 0; dann ist das
        # Budget unbekannt und wird als solches ausgewiesen.
        budget = b.get("total_timesteps") or None
        s_seeds = sorted({x.get("seed") for f in folds
                          for x in f.get("per_seed", []) if x.get("seed")})
        if not s_seeds:
            s_seeds = b.get("seeds") or []
        zeilen.append({
            "timeframe": tf, "reward": kind, "bars": n_bars,
            "bars_per_year": round(cfg.resolved.bars_per_year, 1),
            "n_folds": s.get("n_folds"),
            "agent_sharpe_median": s.get("agent_sharpe_median"),
            "agent_sharpe_std": s.get("agent_sharpe_std"),
            "agent_return_median": s.get("agent_return_median"),
            "buy_hold_sharpe_median": s.get("buy_hold_sharpe_median"),
            "buy_hold_return_median": s.get("buy_hold_return_median"),
            "folds_positive": s.get("folds_positive"),
            "folds_beating_buy_hold": s.get("folds_beating_buy_hold"),
            "folds_beating_random_p95": s.get("folds_beating_random_p95"),
            "steps": budget,
            "seeds": len(s_seeds),
            "fingerprint": b.get("fingerprint"),
        })

    print("\n" + "=" * 118)
    print("Vergleich (Median ueber die Folds je Kombination)")
    print("=" * 118)
    print(f"{'TF':<5}{'Reward':<13}{'Folds':>6}{'Agent Sh.':>11}"
          f"{'Streuung':>10}{'B&H Sh.':>9}{'Agent Rend.':>13}"
          f"{'B&H Rend.':>12}{'positiv':>9}{'> B&H':>8}{'> Zufall':>10}")
    for z in sorted(zeilen, key=lambda x: (x["timeframe"], x["reward"])):
        n = z["n_folds"] or 0
        print(f"{z['timeframe']:<5}{z['reward']:<13}{n:>6}"
              f"{z['agent_sharpe_median'] or float('nan'):>+11.2f}"
              f"{z['agent_sharpe_std'] or float('nan'):>+10.2f}"
              f"{z['buy_hold_sharpe_median'] or float('nan'):>+9.2f}"
              f"{(z['agent_return_median'] or 0)*100:>+12.2f} %"
              f"{(z['buy_hold_return_median'] or 0)*100:>+11.2f} %"
              f"{z['folds_positive'] or 0:>6}/{n:<2}"
              f"{z['folds_beating_buy_hold'] or 0:>5}/{n:<2}"
              f"{z['folds_beating_random_p95'] or 0:>7}/{n:<2}")

    # Gleiches Budget? Sonst ist der Vergleich keiner.
    budgets = {(z["steps"], z["seeds"]) for z in zeilen}
    unbekannt = [z for z in zeilen if not z["steps"]]
    if unbekannt:
        print("\nHinweis: fuer "
              + ", ".join(f"{z['timeframe']}/{z['reward']}" for z in unbekannt)
              + " steht kein Budget im Bericht (vor Einfuehrung von "
                "total_timesteps gerechnet). Ob gleiches Budget vorlag, "
                "ist daraus nicht zu sehen.")
    if len({b for b in budgets if b[0]}) > 1:
        print("\nWarnung: die Kombinationen wurden mit unterschiedlichem "
              "Budget gerechnet:")
        for b in sorted((b for b in budgets if b[0]),
                        key=lambda x: (x[0] or 0, x[1] or 0)):
            welche = [f"{z['timeframe']}/{z['reward']}" for z in zeilen
                      if (z["steps"], z["seeds"]) == b]
            print(f"  {b[0]:,} Schritte, {b[1]} Seed(s): "
                  f"{', '.join(welche)}")
        print("  Damit ist der Vergleich zwischen diesen Zeilen nicht "
              "belastbar. Gleiches Budget neu rechnen (--force).")
    elif len(budgets) == 1 and next(iter(budgets))[0]:
        b = next(iter(budgets))
        print(f"\nGleiches Budget in allen Kombinationen: {b[0]:,} Schritte "
              f"je Fold, {b[1]} Seed(s). Der Vergleich ist insoweit "
              f"belastbar.")

    # Urteil.
    print("\n" + "=" * 118)
    print("Urteil")
    print("=" * 118)
    gueltig = [z for z in zeilen
               if z["agent_sharpe_median"] is not None
               and np.isfinite(z["agent_sharpe_median"])]
    if not gueltig:
        print("Keine verwertbaren Kennzahlen.")
        return 1

    beste = max(gueltig, key=lambda z: z["agent_sharpe_median"])
    schlaegt = [z for z in gueltig
                if (z["folds_beating_buy_hold"] or 0) * 2 > (z["n_folds"] or 1)]
    print(f"Bester Median-Sharpe   {beste['timeframe']}/{beste['reward']} "
          f"{beste['agent_sharpe_median']:+.2f}")
    print(f"Kombinationen, die Buy-and-Hold in der Mehrheit der Folds "
          f"schlagen: {len(schlaegt)} von {len(gueltig)}")
    if schlaegt:
        for z in schlaegt:
            print(f"  {z['timeframe']}/{z['reward']}: "
                  f"{z['folds_beating_buy_hold']}/{z['n_folds']} Folds")
    else:
        print("  keine.")

    # Breite statt Spitze: ein Timeframe, der nur in einer Reward-Variante
    # funktioniert, ist ein Zufallsfund.
    print("\nBreite ueber die Reward-Varianten (gefordert war: bevorzuge, was "
          "ueber eine Spanne haelt):")
    for tf in sorted({z["timeframe"] for z in gueltig}):
        gruppe = [z for z in gueltig if z["timeframe"] == tf]
        if len(gruppe) < 2:
            print(f"  {tf}: nur {len(gruppe)} Variante geprueft, keine "
                  f"Aussage ueber Breite.")
            continue
        werte = [z["agent_sharpe_median"] for z in gruppe]
        print(f"  {tf}: Sharpe {min(werte):+.2f} .. {max(werte):+.2f} "
              f"ueber {len(gruppe)} Varianten, "
              f"{sum(1 for v in werte if v > 0)} davon positiv")

    # Variantenzaehler ueber alles.
    n_obs = int(np.median([
        f.get("test_bars", 0) for _, _, b in vorhanden for f in b.get("folds", [])
    ] or [0]))
    tf_beste = base.with_overrides({"timeframe": beste["timeframe"]})
    print()
    print(overfitting_warning(
        exp_log,
        best_sharpe_annualized=beste["agent_sharpe_median"],
        bars_per_year=tf_beste.resolved.bars_per_year,
        n_observations=max(1, n_obs),
        kind="walkforward",
    ))

    ziel = ROOT / base.multi_tf.report
    if args.tag:
        ziel = ziel.with_name(f"{ziel.stem}_{args.tag}{ziel.suffix}")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    with ziel.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SPALTEN, delimiter=";")
        w.writeheader()
        for z in sorted(zeilen, key=lambda x: (x["timeframe"], x["reward"])):
            w.writerow(z)
    print(f"\nTabelle: {ziel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
