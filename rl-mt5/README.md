# rl-mt5 — PPO-Agent für BTCUSD mit ONNX-Export nach MetaTrader 5

Reproduzierbare Pipeline: Broker-Daten → kausale Features → Gymnasium-Env mit
realistischen Kosten → PPO → Walk-Forward-Validierung → ONNX → MQL5-EA.

**Der Timeframe ist ein einziger Parameter.** `timeframe: H1` in
`config/config.yaml` ändern genügt: Feature-Fenster, Indikatorperioden,
Episodenlänge, Haltedauer-Limits, Walk-Forward-Fenster und die Annualisierung
aller Kennzahlen ziehen automatisch mit (`rlmt5/timeframe.py`).

## Stand

| Stufe | Inhalt | Status |
|---|---|---|
| P0 | Config-Schema, TF-Registry, TF-Skalierung | fertig |
| P1 | Datenbeschaffung, Qualitätsprüfung, Segmentierung | fertig |
| P2 | Features, kausale Indikatoren, Scaler (train-only) | fertig |
| P3 | Gymnasium-Env, Kostenmodell, Reward-Varianten | offen |
| P4 | PPO-Training, Seeds, TensorBoard, Early Stopping | offen |
| P5 | Walk-Forward, gesperrter OOS, Benchmarks, Kennzahlen | offen |
| P6 | ONNX-Export, MQL5-EA, Paritätstest | offen |
| P7 | Demo-/Live-Runbook | offen |

## Setup

```bash
pip install -r requirements.txt
```

`MetaTrader5` ist absichtlich auskommentiert: das Paket läuft nur unter
Windows mit laufendem MT5-Terminal. Ohne MT5 arbeitet die Pipeline mit den
öffentlichen Binance-Archiven.

## Nutzung

```bash
# 1) Daten laden, prüfen, als Parquet ablegen
python scripts/01_fetch_data.py --timeframe M5 M15 M30 H1 H4 D1 --keep-m1

# Broker-Daten (nur Windows). Schreibt zusätzlich die Symbolspezifikation,
# gegen die die Kostenprofile abzugleichen sind.
python scripts/01_fetch_data.py --source mt5 --timeframe H1

# 2) Features prüfen (inkl. Kausalitätsgegenprobe)
python scripts/02_inspect_features.py --timeframe H1 D1

# Tests
python -m pytest tests/ -q
```

## Datenquellen

| Quelle | Zweck | Verfügbarkeit |
|---|---|---|
| `data.binance.vision` | Entwicklung, Forschung, Multi-TF-Vergleich. M1 ab 2017-08, auf Ziel-TF resampelt | überall |
| `MetaTrader5` | Broker-Daten für finale Validierung und Live-Betrieb | nur Windows |
| `api.exchange.coinbase.com` | Zweitquelle für Plausibilitätsprüfung der Broker-Daten | überall |

**Wichtig:** Binance-Spot-Daten sind *nicht* die Daten, auf denen gehandelt
wird. Sie haben keinen Broker-Spread, keine Broker-Pausen und einen anderen
Feed. Die finale Validierung muss auf MT5-Daten laufen — siehe
`docs/LEAKAGE_FINDINGS.md`.

## Kostenprofile

`config/costs/` enthält Profile für Tickmill, FTMO, Binance USDT-M und
Coinbase. Jeder Wert ist mit `[official]`, `[unverified]` oder
`[assumption]` markiert und mit Quelle versehen. Recherchestand 2026-12-09.

Für den Live-Betrieb gilt ausschließlich die Symbolspezifikation des eigenen
Brokers. `scripts/01_fetch_data.py --source mt5` liest sie aus und legt sie
als JSON ab.

## Dokumente

- `docs/PLAN.md` — Projektplan mit Akzeptanzkriterien je Stufe
- `docs/LEAKAGE_FINDINGS.md` — aktive Leakage-Prüfung, Findings und offene Risiken
- `docs/DATA.md` — Datenqualitätsbefund der geladenen Historie
