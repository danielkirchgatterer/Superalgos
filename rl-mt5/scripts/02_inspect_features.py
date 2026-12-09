#!/usr/bin/env python3
"""Features berechnen, pruefen und beschreiben - ohne Training.

Gibt pro Timeframe aus: aufgeloeste Perioden, Warmup, Anteil gueltiger Zeilen,
Verteilungsstatistik der Rohfeatures sowie das Ergebnis der
Kausalitaetsgegenprobe (Zukunft veraendern, Vergangenheit muss gleich
bleiben).

    python scripts/02_inspect_features.py --timeframe M15 H1 H4 D1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from rlmt5.config import Config
from rlmt5.data import load_parquet, parquet_path
from rlmt5.features import FeatureScaler, active_features, compute_features, valid_mask


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="*", default=None)
    ap.add_argument("--train-fraction", type=float, default=0.6,
                    help="Anteil der Historie, auf dem der Scaler gefittet wird")
    args = ap.parse_args()

    base = Config.load(args.config)
    tfs = args.timeframe or [base.timeframe]
    exit_code = 0

    for name in tfs:
        cfg = base.with_overrides({"timeframe": name})
        res = cfg.resolved
        path = parquet_path(ROOT / cfg.data.cache_dir, cfg.data.symbol, name, cfg.data.source)
        print("=" * 78)
        print(f"{name}  ({res.timeframe.minutes} min/Bar, {res.bars_per_year:,.0f} Bars/Jahr, "
              f"Annualisierung sqrt={res.annualization_sqrt:.2f})")
        print("=" * 78)
        if not path.exists():
            print(f"  Keine Daten: {path.name} fehlt. Zuerst scripts/01_fetch_data.py ausfuehren.")
            exit_code = 1
            continue

        df = load_parquet(path)
        cols = active_features(cfg.features.set)
        print(f"  Perioden (aufgeloest): atr={res.features.atr} rsi={res.features.rsi} "
              f"macd={res.features.macd_fast}/{res.features.macd_slow}/{res.features.macd_signal} "
              f"bb={res.features.bollinger} sma={res.features.sma_dist} volz={res.features.volume_z}")
        print(f"  Rollfenster N={res.features.window}, Warmup={res.features.warmup_bars} Bars, "
              f"{len(cols)} Features -> Observation {res.features.window * len(cols)} Werte")
        for w in res.warnings:
            print(f"  WARNUNG: {w}")

        feats = compute_features(df, res.features, cfg.features.set)
        mask = valid_mask(feats)
        print(f"  Bars {len(df):,} | gueltige Feature-Zeilen {mask.sum():,} "
              f"({mask.sum()/len(df)*100:.2f} %)")

        stats = feats.loc[mask].describe().T
        print("\n  Rohfeatures:")
        print("    {:<16s} {:>10s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
            "feature", "mean", "std", "min", "p50", "max"))
        for col in feats.columns:
            r = stats.loc[col]
            print(f"    {col:<16s} {r['mean']:>10.4f} {r['std']:>10.4f} {r['min']:>10.4f} "
                  f"{r['50%']:>10.4f} {r['max']:>10.4f}")

        split = int(len(feats) * args.train_fraction)
        sc = FeatureScaler.fit(feats.iloc[:split], kind=cfg.features.scaler.kind,
                               clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None)
        z = sc.transform(feats)
        tr_mask, te_mask = valid_mask(z.iloc[:split]), valid_mask(z.iloc[split:])
        tr, te = z.iloc[:split].loc[tr_mask], z.iloc[split:].loc[te_mask]
        print(f"\n  Scaler ({sc.kind}) gefittet auf {sc.fit_start} .. {sc.fit_end} "
              f"({sc.fit_rows:,} Zeilen)")
        print("    {:<16s} {:>12s} {:>12s} {:>12s} {:>12s}".format(
            "feature", "train mean", "train std", "test mean", "test std"))
        for col in z.columns:
            print(f"    {col:<16s} {tr[col].mean():>12.3f} {tr[col].std():>12.3f} "
                  f"{te[col].mean():>12.3f} {te[col].std():>12.3f}")
        drift = (te.mean() - tr.mean()).abs()
        worst = drift.idxmax()
        print(f"    -> groesster Verteilungsdrift Train->Test: {worst} "
              f"({drift[worst]:.3f} Sigma). Abweichungen von 0 im Test sind korrekt "
              f"(Scaler kennt die Testdaten nicht) und zeigen Regimewechsel an.")

        # Kausalitaetsgegenprobe auf echten Daten
        cut = int(len(df) * 0.7)
        tampered = df.copy()
        price_cols = ["open", "high", "low", "close", "volume"]
        tampered.loc[tampered.index[cut:], price_cols] = \
            tampered.loc[tampered.index[cut:], price_cols] * 9.0
        f2 = compute_features(tampered, res.features, cfg.features.set)
        same = np.allclose(feats.to_numpy()[:cut], f2.to_numpy()[:cut], equal_nan=True, rtol=0, atol=0)
        print(f"\n  Kausalitaetsgegenprobe (Kurse ab Bar {cut:,} x9): "
              f"{'OK - kein Look-ahead' if same else 'FEHLGESCHLAGEN - LOOK-AHEAD!'}")
        if not same:
            exit_code = 1
        print()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
