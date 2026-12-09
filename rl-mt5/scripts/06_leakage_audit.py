#!/usr/bin/env python3
"""Look-ahead-Bias und Data Leakage auf den echten Daten pruefen.

    python scripts/06_leakage_audit.py --timeframe H1
    python scripts/06_leakage_audit.py --timeframe M15 M30 H1 H4 D1

Jede Pruefung veraendert die Zukunft und schaut, ob sich die Vergangenheit
mitbewegt. Rueckgabewert 1, wenn eine Pruefung fehlschlaegt.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.dataset import segments_from_report
from rlmt5.leakage_audit import audit_summary, run_audit
from rlmt5.splits import simple_train_val_split


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="*", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--features", choices=["v1", "beide"], default="v1",
                    help="Welcher Merkmalssatz geprueft wird. Der zweite Satz "
                         "muss dieselbe Kausalitaetsgarantie erfuellen wie der "
                         "erste; wer nur v1 prueft, prueft nicht den Satz, mit "
                         "dem gemessen wurde.")
    ap.add_argument("--max-bars", type=int, default=20000,
                    help="Obergrenze fuer die Kausalitaetspruefung (Rechenzeit)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    base = Config.load(args.config)
    tfs = args.timeframe or [base.timeframe]
    data_dir = ROOT / base.data.cache_dir

    overall_ok = True
    payload = {}
    for tf in tfs:
        over = {"timeframe": tf}
        if args.profile:
            over["costs"] = {"profile": args.profile}
        if args.features == "beide":
            over["features"] = {"set": {
                "returns_multibar": True, "trend_slope": True,
                "vol_ratio": True, "atr_regime": True,
                "range_position": True, "time_of_day": True,
                "day_of_week": True,
            }}
        cfg = base.with_overrides(over)
        path = parquet_path(data_dir, cfg.data.symbol, tf, cfg.data.source)
        if not path.exists():
            print(f"{tf}: {path.name} fehlt - uebersprungen.")
            continue
        df = load_parquet(path)
        qpath = data_dir / f"quality_{cfg.data.source}_{cfg.data.symbol}_{tf}.json"
        segments = segments_from_report(str(qpath)) if qpath.exists() else None

        # Trainingsgrenze wie im echten Lauf, damit die Scaler-Pruefung die
        # tatsaechlich verwendete Grenze testet.
        train_rng, _ = simple_train_val_split(len(df), cfg)
        sub = df.iloc[:args.max_bars] if len(df) > args.max_bars else df
        train_end = min(train_rng.end, int(len(sub) * 0.6))

        print("=" * 100)
        print(f"{tf}  {len(df):,} Bars  (Pruefung auf {len(sub):,} Bars)  "
              f"Profil {cfg.costs.profile}  Warmup {cfg.resolved.features.warmup_bars} Bars")
        print("=" * 100)
        findings = run_audit(sub, cfg, segments=segments, train_end=train_end,
                             n_bars_full=len(df), full_df=df)
        print(audit_summary(findings))
        print()
        payload[tf] = [
            {"name": f.name, "severity": f.severity, "message": f.message,
             "detail": f.detail} for f in findings
        ]
        if any(f.severity == "fehler" for f in findings):
            overall_ok = False

    out = ROOT / base.run.artifacts_dir / "reports" / "leakage_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Bericht: {out}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
