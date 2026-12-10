#!/usr/bin/env python3
"""Policy als ONNX exportieren, mit Manifest, Scaler-Header und Paritaetsvorlage.

    python scripts/07_export_onnx.py --model artifacts/models/H1_penalized_tickmill_seed42_best.zip
    python scripts/07_export_onnx.py --timeframe H1 --reward penalized   # bestes Modell suchen

Erzeugt in export.onnx_dir:
  <name>.onnx            die Policy (Beobachtung -> 3 Logits)
  <name>.manifest.json   Perioden, Fenster, Featurenamen, Fingerprint
  RLScaler.mqh           Zentrum und Streuung des Scalers als MQL5-Header
  <name>.parity.json     Referenzvektoren aus echten Bars fuer den MQL5-Test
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
from rlmt5.dataset import build_dataset, segments_from_report
from rlmt5.export_onnx import (
    assert_features_portable,
    assert_single_file,
    export_policy,
    reference_vectors,
    write_parity_csv,
    verify_onnx,
    write_manifest,
)
from rlmt5.features import FeatureScaler, compute_features, feature_set_override
from rlmt5.splits import simple_train_val_split


def _find_model(cfg: Config, reward: str | None) -> Path | None:
    pats = [f"*{cfg.timeframe}_{reward or cfg.reward.kind}_*best.zip"]
    root = ROOT / cfg.run.artifacts_dir / "models"
    cands = sorted(
        (p for pat in pats for p in root.rglob(pat)),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    return cands[0] if cands else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--timeframe", default=None)
    ap.add_argument("--reward", default=None, choices=["pnl", "diff_sharpe", "penalized"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--features", choices=["v1", "v2", "beide"], default="v1",
                    help="Merkmalssatz. beide = alle zwanzig; v2 = nur der "
                         "zweite Satz (Ablation). Der Export verlangt, dass "
                         "MQL5 jedes aktive Feature kennt.")
    ap.add_argument("--model", default=None, help="Pfad zum .zip; sonst wird gesucht")
    ap.add_argument("--name", default=None, help="Basisname der Ausgabedateien")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("export")

    over = {}
    if args.timeframe:
        over["timeframe"] = args.timeframe
    if args.reward:
        over["reward"] = {"kind": args.reward}
    if args.profile:
        over["costs"] = {"profile": args.profile}
    satz = feature_set_override(args.features)
    if satz:
        over["features"] = satz
    cfg = Config.load(args.config)
    if over:
        cfg = cfg.with_overrides(over)

    # Vor allem anderen: sind die aktiven Features in MQL5 ueberhaupt
    # vorhanden? Sonst ist der ganze Export nicht paritaetsfaehig.
    from rlmt5.features import active_features
    try:
        assert_features_portable(active_features(cfg.features.set))
    except ValueError as e:
        log.error("%s", e)
        return 1

    model_path = Path(args.model) if args.model else _find_model(cfg, args.reward)
    if model_path is None or not Path(model_path).exists():
        log.error("Kein Modell gefunden. Mit --model einen Pfad angeben oder "
                  "zuerst scripts/04_train.py laufen lassen.")
        return 1

    from stable_baselines3 import PPO
    model = PPO.load(model_path, device="cpu")
    log.info("Modell geladen: %s", model_path)

    # Datensatz mit demselben Scaler wie im Training, damit die
    # Referenzvektoren zur exportierten Policy passen.
    data_dir = ROOT / cfg.data.cache_dir
    dpath = parquet_path(data_dir, cfg.data.symbol, cfg.timeframe, cfg.data.source)
    if not dpath.exists():
        log.error("%s fehlt - zuerst scripts/01_fetch_data.py ausfuehren.", dpath.name)
        return 1
    df = load_parquet(dpath)
    qpath = data_dir / f"quality_{cfg.data.source}_{cfg.data.symbol}_{cfg.timeframe}.json"
    segments = segments_from_report(str(qpath)) if qpath.exists() else None

    train_rng, val_rng = simple_train_val_split(len(df), cfg)
    feats_train = compute_features(df.iloc[train_rng.start:train_rng.end],
                                   cfg.resolved.features, cfg.features.set)
    scaler = FeatureScaler.fit(
        feats_train, kind=cfg.features.scaler.kind,
        clip_sigma=cfg.features.clip.sigma if cfg.features.clip.enabled else None,
    )
    full = build_dataset(df, cfg, scaler, segments=segments)
    val_ds = full.slice(val_rng.start, val_rng.end)

    name = args.name or f"{cfg.timeframe}_{cfg.reward.kind}_{cfg.costs.profile}"
    out_dir = ROOT / cfg.export.onnx_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = export_policy(model, cfg, out_dir / f"{name}.onnx",
                              opset=cfg.export.onnx_opset, verify=True)

    manifest = write_manifest(model, cfg, val_ds, onnx_path, opset=cfg.export.onnx_opset)
    mpath = manifest.to_json(out_dir / f"{name}.manifest.json")

    mqh = out_dir / "RLScaler.mqh"
    scaler.to_mqh(mqh, resolved=cfg.resolved.features,
                  window=cfg.resolved.features.window,
                  env=cfg.resolved.env)

    n_ref = cfg.export.parity.reference_bars
    refs = reference_vectors(model, val_ds, cfg, n=n_ref)
    # Fuer MQL5 zusaetzlich als CSV, mit den Bars, auf denen Python gerechnet
    # hat. Im Strategy Tester liegen Brokerbars vor; wer die Formel pruefen
    # will, darf nicht die Datenunterschiede mitmessen.
    bars_csv, expect_csv = write_parity_csv(
        df, refs,
        out_dir / f"{name}.bars.csv", out_dir / f"{name}.expect.csv",
        index_offset=val_rng.start,
        resolved=cfg.resolved.features,
    )
    ppath = out_dir / f"{name}.parity.json"
    ppath.write_text(json.dumps({
        "manifest": manifest.model_file,
        "timeframe": cfg.timeframe,
        "symbol": cfg.data.mt5_symbol,
        "tolerance_feature": cfg.export.parity.tolerance_feature,
        "tolerance_action_mismatch": cfg.export.parity.tolerance_action_mismatch,
        "n_vectors": len(refs),
        "vectors": refs,
    }, indent=2), encoding="utf-8")

    diff, mism = verify_onnx(model, onnx_path, n_obs=manifest.n_obs, n_samples=512)
    weight_bytes = assert_single_file(onnx_path)

    print()
    print("=" * 96)
    print(f"Export {name}")
    print("=" * 96)
    print(f"  Modell            {model_path}")
    print(f"  ONNX              {onnx_path.name} "
          f"({onnx_path.stat().st_size/1024:.1f} KB, Opset {cfg.export.onnx_opset}, "
          f"{weight_bytes/1024:.0f} KB Gewichte in derselben Datei)")
    print(f"  Eingang           obs (1, {manifest.n_obs}) float32")
    print(f"  Ausgang           logits (1, 3) float32  ->  argmax = "
          f"{'/'.join(manifest.actions)}")
    print(f"  Beobachtung       {manifest.window} Bars x {manifest.n_features} Features "
          f"+ {len(manifest.state_names)} Zustandswerte = {manifest.n_obs}")
    print(f"  Features          {', '.join(manifest.feature_names)}")
    print(f"  Perioden          {manifest.periods}")
    print(f"  Warmup            {manifest.warmup_bars} Bars")
    print(f"  Manifest          {mpath.name}")
    print(f"  Scaler-Header     {mqh.name}")
    print(f"  Paritaetsvorlage  {ppath.name} ({len(refs)} Vektoren)")
    print(f"  fuer MQL5         {bars_csv.name} ({sum(1 for _ in bars_csv.open())-1} Bars), "
          f"{expect_csv.name}")
    print(f"  ONNX vs. PyTorch  max. Abweichung {diff:.3g}, "
          f"{mism} abweichende Aktionen (Toleranz 1e-5 / 0)")
    print()
    print("Naechster Schritt: beide Dateien nach MQL5/Files kopieren und")
    print(f"  {mqh.name} nach MQL5/Include. Dann den Paritaetstest im")
    print("  Strategy Tester fahren (mql5/RLParityTest.mq5).")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
