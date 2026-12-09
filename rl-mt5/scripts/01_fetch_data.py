#!/usr/bin/env python3
"""Kursdaten laden, resampeln, pruefen und als Parquet ablegen.

Beispiele
---------
    # Ziel-TF aus config.yaml
    python scripts/01_fetch_data.py

    # mehrere Timeframes in einem Lauf
    python scripts/01_fetch_data.py --timeframe M15 M30 H1 H4 D1

    # Broker-Daten (nur Windows, MT5-Terminal muss laufen)
    python scripts/01_fetch_data.py --source mt5 --timeframe H1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from rlmt5 import data as dm
from rlmt5.config import Config
from rlmt5.data_quality import check_and_segment, compare_sources
from rlmt5.timeframe import TimeframeRegistry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", nargs="*", default=None, help="Ueberschreibt config.timeframe")
    ap.add_argument("--source", default=None, choices=["binance_vision", "mt5"])
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--keep-m1", action="store_true", help="M1-Rohdaten als Parquet behalten")
    ap.add_argument("--cross-check", action="store_true", help="Gegen Coinbase pruefen")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-7s %(message)s",
    )
    log = logging.getLogger("fetch")

    cfg = Config.load(args.config)
    overrides: dict = {"data": {}}
    if args.source:
        overrides["data"]["source"] = args.source
    if args.start:
        overrides["data"]["start"] = args.start
    if args.end:
        overrides["data"]["end"] = args.end
    if overrides["data"]:
        cfg = cfg.with_overrides(overrides)

    registry = TimeframeRegistry.load()
    targets = [registry.get(t) for t in (args.timeframe or [cfg.timeframe])]
    cache_dir = ROOT / cfg.data.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    source = cfg.data.source

    # ---------------------------------------------------------------- laden
    if source == "binance_vision":
        symbol = cfg.data.symbol
        log.info("Lade M1-Archive %s %s..%s von data.binance.vision",
                 symbol, cfg.data.start, cfg.data.end)
        m1 = dm.fetch_binance_m1(symbol, cfg.data.start, cfg.data.end, cache_dir)
        log.info("M1 geladen: %s Bars, %s .. %s", f"{len(m1):,}", m1.index[0], m1.index[-1])
        if args.keep_m1:
            p = dm.save_parquet(m1, dm.parquet_path(cache_dir, symbol, "M1", source))
            log.info("M1-Parquet: %s (%.1f MB)", p, p.stat().st_size / 1e6)
        base_frames = {tf.name: dm.resample_ohlcv(m1, tf) for tf in targets}
    elif source == "mt5":
        symbol = cfg.data.mt5_symbol
        log.info("Lade Broker-Daten %s ueber MetaTrader5", symbol)
        base_frames = {}
        for tf in targets:
            df = dm.fetch_mt5(symbol, tf, cfg.data.start, cfg.data.end)
            base_frames[tf.name] = (df, dm.ResampleReport(tf.name, len(df), len(df), 0, 0.0, 1))
        try:
            spec = dm.mt5_symbol_spec(symbol)
            spec_path = cache_dir / f"mt5_symbol_spec_{symbol}.json"
            spec_path.write_text(pd.Series(spec).to_json(indent=2), encoding="utf-8")
            log.info("Symbolspezifikation gespeichert: %s", spec_path)
            log.warning("VERBINDLICHE Broker-Werte - config/costs/*.yaml dagegen abgleichen: "
                        "contract_size=%s min_lot=%s swap_mode=%s swap_long=%s swap_short=%s",
                        spec["contract_size"], spec["min_lot"], spec["swap_mode"],
                        spec["swap_long"], spec["swap_short"])
        except dm.DataError as exc:
            log.warning("Symbolspezifikation nicht lesbar: %s", exc)
    else:
        log.error("data.source=%r wird von diesem Skript nicht geladen.", source)
        return 2

    # ----------------------------------------------------- pruefen + ablegen
    failed = False
    for tf in targets:
        df, rs = base_frames[tf.name]
        c = cfg.with_overrides({"timeframe": tf.name})
        res = c.resolved
        clean, report = check_and_segment(
            df, tf,
            symbol=symbol,
            source=source,
            max_gap_bars=cfg.data.quality.max_gap_bars,
            max_abs_return_atr=cfg.data.quality.max_abs_return_atr,
            atr_period=res.features.atr,
            drop_duplicates=cfg.data.quality.drop_duplicates,
            fail_on_ohlc_violation=cfg.data.quality.fail_on_ohlc_violation,
            min_segment_bars=res.features.warmup_bars + res.env.min_episode_length,
            resample_incomplete_bars=rs.incomplete_bars,
        )
        path = dm.save_parquet(clean, dm.parquet_path(cache_dir, symbol, tf.name, source))
        rpath = report.to_json(cache_dir / f"quality_{source}_{symbol}_{tf.name}.json")
        print()
        print(report.summary())
        print(f"  Parquet           {path.name} ({path.stat().st_size/1e6:.1f} MB)")
        print(f"  Report            {rpath.name}")
        if res.warnings:
            for w in res.warnings:
                log.warning("%s: %s", tf.name, w)
        if not report.segments:
            log.error("%s: kein Segment ist lang genug fuer Warmup (%d) + Episode (%d) = %d Bars. "
                      "Zeitraum verlaengern oder episode.length verkleinern.",
                      tf.name, res.features.warmup_bars, res.env.episode_length,
                      res.features.warmup_bars + res.env.episode_length)
            failed = True

        if args.cross_check or cfg.data.cross_check.enabled:
            try:
                sec = dm.fetch_coinbase_candles(
                    "BTC-USD", granularity=tf.seconds,
                    start=str(clean.index[0]), end=str(clean.index[-1]),
                )
                cmp_res = compare_sources(clean, sec,
                                          max_median_rel_dev=cfg.data.cross_check.max_median_rel_dev)
                print(f"  Cross-Check       Coinbase: {cmp_res['overlapping_bars']:,} gemeinsame Bars, "
                      f"Median-Abweichung {cmp_res['median_rel_dev']*100:.3f} %, "
                      f"p99 {cmp_res['p99_rel_dev']*100:.3f} % -> "
                      f"{'OK' if cmp_res['passed'] else 'AUFFAELLIG'}")
            except Exception as exc:                 # noqa: BLE001 - Zweitquelle ist optional
                log.warning("Cross-Check fehlgeschlagen: %s", exc)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
