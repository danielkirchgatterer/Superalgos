#!/usr/bin/env python3
"""Der gesperrte Out-of-Sample-Block. Einmal verwendbar.

    python scripts/14_final_oos.py --dry-run          # zeigt nur, was passieren wuerde
    python scripts/14_final_oos.py --unlock --horizon 6 --min-holding 6h \
        --profile tickmill_relativ --features beide --kind boosting

Dieser Block ist die letzten 15 Prozent der Historie. Er wurde waehrend der
ganzen Entwicklung von jeder Trainings- und Walk-Forward-Routine ausgeschlossen
(``splits.development_range``, ``assert_oos_untouched``), und zwar inklusive
Purge-Abstand, damit auch die Indikator-Rueckschau ihn nicht beruehrt.

WARUM ER EINMAL VERWENDBAR IST
Jede Messung auf denselben Daten, aus der eine Entscheidung folgt, verbraucht
deren Aussagekraft. Wer hier zwei Varianten probiert und die bessere nimmt,
hat ein zweites Entwicklungsfenster und keinen Out-of-Sample-Test mehr -- und
das ist nicht reparabel, auch nicht durch eine Korrekturrechnung. Deshalb:

  * Es wird GENAU EINE Variante gemessen, die vorher festgelegt ist.
  * Jede Verwendung wird im Experiment-Protokoll als ``kind="oos"``
    festgehalten, mit der Variante. Eine zweite Verwendung ist damit
    sichtbar und muss im Bericht stehen.
  * Das Skript verweigert eine zweite Verwendung, solange nicht ``--force``
    gesetzt ist, und schreibt dann eine Warnung in den Bericht.

Der Vergleich laeuft gegen Buy-and-Hold auf demselben Block, mit denselben
Kosten. Ein positives Ergebnis hier ist der erste Wert dieses Projekts, der
keine Mehrfachtest-Korrektur braucht. Ein negatives beendet die Frage.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Versionierter Zaehler der Verwendungen des gesperrten Blocks. Liegt NICHT
# unter artifacts/, damit er einen frischen Klon ueberlebt; enthaelt nur
# Kennzahlen, keine Kursdaten.
LEDGER = ROOT / "oos_usage.json"


def _ledger_lesen() -> list[dict]:
    if not LEDGER.exists():
        return []
    try:
        inhalt = json.loads(LEDGER.read_text())
    except json.JSONDecodeError:
        # Ein unlesbarer Zaehler darf die Sperre nicht oeffnen.
        return [{"timestamp": "?", "variant": f"{LEDGER.name} unlesbar"}]
    if isinstance(inhalt, dict):
        inhalt = [inhalt]
    return [e for e in inhalt if isinstance(e, dict)]


def _ledger_schreiben(eintrag: dict) -> None:
    bisher = _ledger_lesen()
    bisher.append(eintrag)
    LEDGER.write_text(json.dumps(bisher, indent=2) + "\n")


import numpy as np

from rlmt5.benchmarks import buy_and_hold, constant_policy, random_policy
from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.experiment_log import ExperimentEntry, ExperimentLog
from rlmt5.features import FeatureScaler, compute_features, feature_set_override
from rlmt5.splits import development_range, final_oos_range, simple_train_val_split
from rlmt5.supervised import (
    evaluate_classifier, fit_classifier, tradeable_target, train_range_for_horizon,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", default="H1")
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--min-holding", default="6h")
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--features", choices=["v1", "v2", "beide"], default="beide")
    ap.add_argument("--kind", choices=["boosting", "logreg"], default="boosting")
    ap.add_argument("--model", choices=["supervised", "ppo"], default="supervised",
                    help="Was gemessen wird. ppo trainiert eine PPO-Policy auf "
                         "dem Entwicklungsbereich (Auswahl ueber das "
                         "Validierungsfenster, nie ueber den gesperrten Block) "
                         "und fuehrt sie einmal darauf aus. Nur ppo ist "
                         "exportierbar; der Klassifikator ist die Messlatte.")
    ap.add_argument("--reward", default=None,
                    choices=["pnl", "diff_sharpe", "penalized"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[42],
                    help="Seeds fuer --model ppo. Die Auswahl zwischen ihnen "
                         "laeuft ueber das Validierungsfenster.")
    ap.add_argument("--steps", type=int, default=60_000,
                    help="Schritte je Seed fuer --model ppo")
    ap.add_argument("--profile", default="tickmill_relativ")
    ap.add_argument("--dry-run", action="store_true",
                    help="Nur zeigen, welcher Block und welche Variante gemessen "
                         "wuerden. Aendert nichts und verbraucht nichts.")
    ap.add_argument("--unlock", action="store_true",
                    help="Den gesperrten Block tatsaechlich verwenden.")
    ap.add_argument("--force", action="store_true",
                    help="Auch dann, wenn der Block schon einmal verwendet wurde. "
                         "Die Warnung steht danach im Bericht.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    base = Config.load(args.config)
    ov: dict = {"timeframe": args.timeframe,
                "costs": {"profile": args.profile},
                "env": {"limits": {"min_holding": args.min_holding}}}
    satz = feature_set_override(args.features)
    if satz:
        ov["features"] = satz
    if args.reward:
        ov["reward"] = {"kind": args.reward}
    cfg = base.with_overrides(ov)

    if args.model == "ppo":
        variante = (f"oos|{cfg.fingerprint()}|{args.timeframe}|ppo"
                    f"|{args.features}|reward={cfg.reward.kind}"
                    f"|mh{cfg.resolved.env.min_holding}|steps{args.steps}")
        beschreibung = (f"{args.timeframe}/ppo/{args.features} "
                        f"reward={cfg.reward.kind} "
                        f"min_hold={cfg.resolved.env.min_holding} "
                        f"steps={args.steps} seeds={args.seeds}")
    else:
        variante = (f"oos|{cfg.fingerprint()}|{args.timeframe}|{args.kind}"
                    f"|{args.features}|h{args.horizon}"
                    f"|mh{cfg.resolved.env.min_holding}|thr{args.threshold:.2f}")
        beschreibung = (f"{args.timeframe}/{args.kind}/{args.features} "
                        f"h={args.horizon} "
                        f"min_hold={cfg.resolved.env.min_holding} "
                        f"thr={args.threshold:.2f}")

    data_dir = ROOT / base.data.cache_dir
    pfad = parquet_path(data_dir, cfg.data.symbol, args.timeframe, cfg.data.source)
    if not pfad.exists():
        print(f"Keine Kursdaten: {pfad}")
        return 1
    df = load_parquet(pfad)
    n = len(df)
    oos = final_oos_range(n, cfg)
    if oos is None:
        print("Kein OOS-Block konfiguriert (walkforward.final_oos.enabled).")
        return 1
    dev = development_range(n, cfg)

    log = ExperimentLog(ROOT / cfg.run.artifacts_dir / "experiments.jsonl")
    frueher = [e for e in log.entries(kind="oos")]
    # Das Experiment-Protokoll liegt unter artifacts/ und ist nicht versioniert.
    # In einem frischen Klon stuende es leer da, und der verbrauchte Block saehe
    # unbenutzt aus -- genau der Fehler, den die Sperre verhindern soll. Darum
    # zusaetzlich ein versionierter Zaehler. Die Sperre greift, wenn EINER der
    # beiden eine Verwendung kennt.
    ledger_verwendungen = _ledger_lesen()

    print("=" * 100)
    print("GESPERRTER OUT-OF-SAMPLE-BLOCK")
    print("=" * 100)
    print(f"  Timeframe            {args.timeframe}, {n:,} Bars")
    print(f"  Entwicklungsbereich  Bar 0 .. {dev.end:,}  "
          f"({df.index[0].date()} .. {df.index[dev.end-1].date()})")
    print(f"  Gesperrter Block     Bar {oos.start:,} .. {oos.end:,}  "
          f"({df.index[oos.start].date()} .. {df.index[oos.end-1].date()})")
    print(f"  Purge dazwischen     {cfg.resolved.walkforward.purge} Bars")
    print(f"  locked               {cfg.walkforward.final_oos.locked}")
    print(f"  Variante             {beschreibung}  Profil {cfg.costs.profile}")
    # Der Block ist EINE Messung, kein Mittel ueber Folds: sein Standardfehler
    # ist der einer einzelnen Sharpe-Schaetzung. Das gehoert vor das Ergebnis,
    # nicht danach.
    se = (cfg.resolved.bars_per_year / (oos.end - oos.start)) ** 0.5
    print(f"  Standardfehler       +-{se:.2f} auf der annualisierten Sharpe "
          f"({oos.end - oos.start:,} Bars)")
    print(f"  Fruehere Verwendungen {len(frueher)} im Protokoll, "
          f"{len(ledger_verwendungen)} in {LEDGER.name}")
    for e in frueher:
        print(f"     Protokoll  {e.timestamp}  {e.note}")
    for v in ledger_verwendungen:
        print(f"     {LEDGER.name:9s}  {v.get('timestamp')}  {v.get('variant')}")

    if args.dry_run or not args.unlock:
        print("\nNichts gemessen. --unlock setzen, um den Block zu verwenden.")
        print("Vorher lesen, was oben unter 'WARUM ER EINMAL VERWENDBAR IST' steht.")
        return 0

    if (frueher or ledger_verwendungen) and not args.force:
        print("\nABBRUCH: der Block wurde schon verwendet. Eine zweite Messung")
        print("macht ihn zu einem zweiten Entwicklungsfenster. Mit --force")
        print("trotzdem, dann steht die Warnung im Bericht.")
        return 2

    # Scaler und Modell NUR auf dem Entwicklungsbereich.
    quality = data_dir / (f"quality_{cfg.data.source}_{cfg.data.symbol}_"
                          f"{args.timeframe}.json")
    segments = segments_from_report(str(quality)) if quality.exists() else None

    detail: dict = {}
    if args.model == "ppo":
        # Train/Val wie in scripts/04_train.py: die Auswahl zwischen Seeds und
        # Zwischenstaenden laeuft ausschliesslich ueber das
        # Validierungsfenster. Der gesperrte Block wird genau einmal
        # ausgefuehrt, nachdem das Modell endgueltig gewaehlt ist.
        from rlmt5.train import evaluate_model, train as train_ppo

        train_rng, val_rng = simple_train_val_split(n, cfg)
        print(f"  Training             Bar {train_rng.start:,} .. {train_rng.end:,}"
              f"  ({df.index[train_rng.start].date()} .. "
              f"{df.index[train_rng.end-1].date()})")
        print(f"  Validierung          Bar {val_rng.start:,} .. {val_rng.end:,}"
              f"  ({df.index[val_rng.start].date()} .. "
              f"{df.index[val_rng.end-1].date()})")

        feats_train = compute_features(df.iloc[train_rng.start:train_rng.end],
                                       cfg.resolved.features, cfg.features.set)
        scaler = FeatureScaler.fit(
            feats_train, kind=cfg.features.scaler.kind,
            clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
        )
        voll = build_dataset(df, cfg, scaler, segments=segments)
        train_ds = voll.slice(train_rng.start, train_rng.end)
        val_ds = voll.slice(val_rng.start, val_rng.end)

        metrik = cfg.training.early_stopping.metric
        bestes = None
        je_seed = []
        for seed in args.seeds:
            print(f"\n  Seed {seed}: Training ueber {args.steps:,} Schritte ...")
            tr = train_ppo(cfg, train_ds, val_ds, seed=seed,
                           out_dir=ROOT / cfg.run.artifacts_dir / "models" / "oos",
                           tag="oos", total_timesteps=args.steps, verbose=0)
            val_m = tr.final_val_metrics or {}
            wert = float(val_m.get(metrik, float("-inf")) or float("-inf"))
            je_seed.append({"seed": seed, "val_" + metrik: wert,
                            "best_timesteps": tr.best_timesteps,
                            "stopped_early": tr.stopped_early,
                            "model_path": str(tr.model_path)})
            print(f"  Seed {seed}: Validierung {metrik} {wert:+.2f}"
                  f"  (bestes Modell bei {tr.best_timesteps:,} Schritten)")
            if bestes is None or wert > bestes[0]:
                bestes = (wert, tr)
        if bestes is None:
            print("Kein Modell trainiert.")
            return 1
        from stable_baselines3 import PPO
        model = PPO.load(bestes[1].model_path, device="cpu")
        detail = {"ppo": {"seeds": je_seed, "selected_val_" + metrik: bestes[0],
                          "selected_seed": bestes[1].seed,
                          "selected_model": str(bestes[1].model_path),
                          "steps_per_seed": args.steps,
                          "selection_metric": metrik}}
        print(f"\n  Gewaehlt: Seed {bestes[1].seed} "
              f"({metrik} {bestes[0]:+.2f} auf der Validierung)")

        test = voll.slice(oos.start, oos.end)
        m = evaluate_model(model, test, cfg)
    else:
        feats_dev = compute_features(df.iloc[dev.start:dev.end],
                                     cfg.resolved.features, cfg.features.set)
        scaler = FeatureScaler.fit(
            feats_dev, kind=cfg.features.scaler.kind,
            clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
        )
        voll = build_dataset(df, cfg, scaler, segments=segments)
        ziel = tradeable_target(df, horizon=args.horizon)
        tr_start, tr_ende = train_range_for_horizon(dev.start, dev.end, args.horizon)
        res = fit_classifier(voll, ziel, index_range=(tr_start, tr_ende),
                             kind=args.kind)
        detail = {"train_auc": float(res.train_auc)}

        test = voll.slice(oos.start, oos.end)
        m = evaluate_classifier(res, test, cfg, threshold=args.threshold)
    bh = buy_and_hold(test, cfg, with_costs=True)
    # Dauerhaft short und dauerhaft flat gehoeren dazu: in einem fallenden
    # Markt verliert Buy-and-Hold, und "der Agent verliert weniger" ist dann
    # keine Aussage. Beschreibend, keine Modellauswahl.
    kurz = constant_policy(test, cfg, 0, with_costs=True)
    flach = constant_policy(test, cfg, 1, with_costs=True)
    rnd = random_policy(test, cfg, seeds=cfg.evaluation.benchmarks.random_seeds)

    print("\n" + "=" * 100)
    print("ERGEBNIS auf dem gesperrten Block")
    print("=" * 100)
    print(f"{'':22}{'Sharpe':>9}{'Sortino':>9}{'Rendite':>10}{'Max-DD':>9}"
          f"{'Trades':>8}{'Winrate':>9}{'Kosten':>9}")
    for name, x in (("Agent", m), ("Buy-and-Hold", bh)):
        print(f"{name:22}{x.sharpe:>+9.2f}{x.sortino:>+9.2f}"
              f"{x.net_return*100:>+9.2f}%{x.max_drawdown*100:>8.2f}%"
              f"{x.n_trades:>8}{x.win_rate*100:>8.1f}%{x.total_costs:>9.0f}")
    # random_policy liefert ein Buendel von Durchlaeufen, keine einzelne
    # Metrik: die Werte muessen ueber mean/quantile gelesen werden.
    print(f"{'Random (Mittel)':22}{rnd.mean('sharpe'):>+9.2f}"
          f"{rnd.mean('sortino'):>+9.2f}{rnd.mean('net_return')*100:>+9.2f}%"
          f"{rnd.mean('max_drawdown')*100:>8.2f}%{rnd.mean('n_trades'):>8.0f}"
          f"{rnd.mean('win_rate')*100:>8.1f}%{rnd.mean('total_costs'):>9.0f}")
    print(f"{'Random (95 %-Quantil)':22}{rnd.quantile('sharpe', 0.95):>+9.2f}")
    for name, x in (("Dauerhaft short", kurz), ("Dauerhaft flat", flach)):
        print(f"{name:22}{x.sharpe:>+9.2f}{x.sortino:>+9.2f}"
              f"{x.net_return*100:>+9.2f}%{x.max_drawdown*100:>8.2f}%"
              f"{x.n_trades:>8}{x.win_rate*100:>8.1f}%{x.total_costs:>9.0f}")
    if "train_auc" in detail:
        print(f"\nTrain-AUC auf dem Entwicklungsbereich  {detail['train_auc']:.4f}")
    besser = m.sharpe > bh.sharpe
    beste_konstant = max((("Buy-and-Hold", bh.sharpe, bh.net_return),
                          ("dauerhaft short", kurz.sharpe, kurz.net_return),
                          ("dauerhaft flat", flach.sharpe, flach.net_return)),
                         key=lambda t: t[1])
    print(f"\nAgent besser als Buy-and-Hold: {'JA' if besser else 'NEIN'}")
    print(f"Beste konstante Politik auf diesem Block: {beste_konstant[0]} "
          f"(Sharpe {beste_konstant[1]:+.2f}, Rendite {beste_konstant[2]*100:+.2f} %)")
    if m.sharpe <= beste_konstant[1]:
        print("  -> Der Agent bleibt darunter. Er hatte die Aktion zur "
              "Verfuegung und hat sie nicht genutzt.")
    abstand = (m.sharpe - bh.sharpe) / se if se > 0 else float("nan")
    print(f"Abstand zu Buy-and-Hold  {m.sharpe - bh.sharpe:+.2f} Sharpe "
          f"= {abstand:+.2f} Standardfehler")
    print(f"Abstand zu Null          {m.sharpe:+.2f} Sharpe "
          f"= {m.sharpe / se:+.2f} Standardfehler")
    if abs(m.sharpe - bh.sharpe) < 2 * se:
        print("  -> unter zwei Standardfehlern: dieser Block kann die Frage "
              "nicht entscheiden.")
    # evaluate_model laeuft bewusst ohne Drawdown-Stopp und Haltedauer-Limit,
    # damit Agent und Benchmarks denselben Zeitraum abdecken. Der EA stoppt
    # dagegen bei InpMaxDrawdownPct. Steht der gemessene Drawdown darueber,
    # waere der EA vorher ausgestiegen -- das gehoert in den Bericht.
    if m.max_drawdown > cfg.env.limits.max_drawdown_stop:
        print(f"\nACHTUNG: gemessener Drawdown {m.max_drawdown*100:.1f} % liegt "
              f"ueber dem Stopp von {cfg.env.limits.max_drawdown_stop*100:.0f} %.")
        print("Die Messung laeuft ohne Stopp, damit Agent und Benchmarks "
              "denselben Zeitraum abdecken (siehe train.evaluate_model).")
        print("Der EA waere mit InpMaxDrawdownPct vorher ausgestiegen; diese "
              "Rendite ist nicht die, die er erzielt haette.")

    e = ExperimentEntry.from_config(
        cfg, kind="oos", metrics=m,
        n_observations=oos.end - oos.start,
        note=(f"GESPERRTER BLOCK {df.index[oos.start].date()}.."
              f"{df.index[oos.end-1].date()}  "
              + beschreibung
              + ("  WARNUNG: zweite Verwendung (--force)" if frueher else "")),
    )
    e.variant = variante
    log.append(e)

    bericht = ROOT / cfg.run.artifacts_dir / "reports" / "final_oos.json"
    bericht.parent.mkdir(parents=True, exist_ok=True)
    frueherer_inhalt = json.loads(bericht.read_text()) if bericht.exists() else []
    if not isinstance(frueherer_inhalt, list):
        frueherer_inhalt = [frueherer_inhalt]
    frueherer_inhalt.append({
        "variant": variante,
        "timeframe": args.timeframe, "horizon": args.horizon,
        "min_holding": cfg.resolved.env.min_holding,
        "threshold": args.threshold, "features": args.features,
        "model": "ppo" if args.model == "ppo" else args.kind,
        "cost_profile": cfg.costs.profile,
        "reward_kind": cfg.reward.kind,
        "standard_error": float(se),
        "oos_start": str(df.index[oos.start]), "oos_end": str(df.index[oos.end-1]),
        "oos_bars": oos.end - oos.start,
        **detail,
        "agent": {"sharpe": m.sharpe, "sortino": m.sortino,
                  "net_return": m.net_return, "max_drawdown": m.max_drawdown,
                  "n_trades": m.n_trades, "win_rate": m.win_rate,
                  "profit_factor": m.profit_factor,
                  "avg_holding_bars": m.avg_holding_bars,
                  "total_costs": m.total_costs},
        "buy_and_hold": {"sharpe": bh.sharpe, "net_return": bh.net_return,
                         "max_drawdown": bh.max_drawdown},
        "constant_short": {"sharpe": kurz.sharpe, "net_return": kurz.net_return,
                           "max_drawdown": kurz.max_drawdown},
        "constant_flat": {"sharpe": flach.sharpe, "net_return": flach.net_return},
        "random_policy": {"sharpe_mean": rnd.mean("sharpe"),
                          "sharpe_p95": rnd.quantile("sharpe", 0.95),
                          "net_return_mean": rnd.mean("net_return"),
                          "n_trades_mean": rnd.mean("n_trades")},
        "risk_limits_applied": False,
        "beats_buy_and_hold": bool(besser),
        "second_use": bool(frueher or ledger_verwendungen),
    })
    bericht.write_text(json.dumps(frueherer_inhalt, indent=2))
    _ledger_schreiben({
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "variant": beschreibung,
        "oos_start": str(df.index[oos.start]),
        "oos_end": str(df.index[oos.end - 1]),
        "oos_bars": oos.end - oos.start,
        "agent_sharpe": round(float(m.sharpe), 4),
        "bh_sharpe": round(float(bh.sharpe), 4),
        "standard_error": round(float(se), 4),
        "second_use": bool(frueher or ledger_verwendungen),
    })
    print(f"\nProtokolliert als kind='oos'. Bericht: {bericht}")
    print(f"Versionierter Zaehler: {LEDGER}")
    print("Dieser Block ist jetzt verbraucht. Jede weitere Messung darauf ist")
    print("eine Entwicklungsmessung und als solche zu berichten.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
