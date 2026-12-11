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
| P3 | Gymnasium-Env, Kostenmodell, Reward-Varianten | fertig |
| P4 | PPO-Training, Seeds, TensorBoard, Early Stopping | fertig |
| P5 | Walk-Forward, gesperrter OOS, Benchmarks, Kennzahlen | fertig |
| P6 | ONNX-Export, MQL5-EA, Paritätstest | ONNX fertig, EA offen |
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

# 3) Messlatte bestimmen: Buy&Hold und Random-Policy, mit und ohne Kosten
python scripts/03_backtest_benchmarks.py --timeframe H1 --profile tickmill ftmo

# 4) Trainieren (OOS bleibt gesperrt), mehrere Seeds
#    --features {v1,v2,beide}: v1 = die zehn Standardindikatoren,
#    beide = alle zwanzig. Derselbe Schalter in 05, 06, 07 und 11.
python scripts/04_train.py --timeframe H1 --reward penalized --seeds 42 1337 2024
python scripts/04_train.py --timeframe H1 --features beide --profile tickmill_relativ

# 5) Rollierender Walk-Forward: 24 Folds, Benchmarks je Fold
python scripts/05_walkforward.py --timeframe H1 --reward pnl diff_sharpe penalized

# 6) Leakage-Audit auf den echten Daten (Rueckgabewert 1 bei Fehlschlag)
python scripts/06_leakage_audit.py --timeframe M15 M30 H1 H4 D1

# 7) Policy als ONNX exportieren, mit Manifest und Paritaetsvorlage
#    --features muss dasselbe sein wie im Training, sonst bricht der Export
#    mit der Portabilitaetspruefung ab.
python scripts/07_export_onnx.py --timeframe H1 --reward penalized --features beide

# 8) Kosten-Sensitivitaet: haelt der Vorteil bei doppeltem Spread?
#    Trainiert nicht neu, misst die gewaehlten Modelle mit hoeheren Kosten.
python scripts/08_spread_sensitivity.py --timeframe H1 --factors 1 2 3

# 9) Derselbe Ablauf ueber mehrere Timeframes, dann der Vergleich
python scripts/09_multi_tf.py --reuse          # nur vorhandene Berichte
python scripts/09_multi_tf.py --timeframes M15 H1 H4 --steps 60000

# 10) Vortest vor jedem weiteren Training: steckt in den Features ueberhaupt
#     Information ueber die Richtung? ROC-AUC je Walk-Forward-Fenster.
#     Kostet Minuten statt Stunden und beantwortet die Vorfrage.
python scripts/10_signal_check.py --timeframe H1 H4 D1 --horizons 1 6 24

# 11) Messlatte fuer PPO: ein Klassifikator als Policy im echten Env, mit
#     denselben Kosten. Ist er negativ, reicht die Information nicht fuer
#     den Spread. Ist er positiv und PPO nicht, schoepft PPO nicht aus.
python scripts/11_supervised_baseline.py --timeframe H1 --features beide \
  --horizon 24 --min-holding 24h --thresholds 0 0.05 0.10

# 12) Die Latte, an der alles zu lesen ist: welche Trefferquote muesste eine
#     Strategie haben, um die Kosten zu decken? Zeigt auch, wie stark der
#     feste USD-Spread das Ergebnis vom Kursniveau abhaengig macht.
python scripts/12_breakeven.py --timeframe H1 H4 D1

# 13) Overfitting-Bilanz: wie viele Varianten wurden geprueft, und haelt der
#     beste Wert das aus?
python scripts/13_overfitting_report.py --kind supervised

# 14) Der gesperrte Out-of-Sample-Block. EINMAL verwendbar. --dry-run zeigt,
#     welcher Block und welche Variante gemessen wuerden, ohne etwas zu
#     verbrauchen. Erst mit --unlock wird gemessen.
python scripts/14_final_oos.py --dry-run

# 15) PPO gegen Klassifikator auf identischen Testfenstern. Ordnet die Folds
#     ueber Zeitstempel zu, nicht ueber Foldnummern -- verschiedener Purge
#     bedeutet verschiedene Fenster.
python scripts/15_ppo_vs_supervised.py

# 16) Long/Flat-Regimefilter: die Antwort auf ein kostendominiertes Problem.
#     Regel ohne freie Parameter (Faber 2007, 200-Tage-SMA), also nichts zu
#     ueberfitten. Hebt den Sharpe nicht, senkt den Maximalverlust in 19 von
#     21 Fenster/TF-Kombinationen. Siehe docs/RESULTS.md.
python scripts/16_regime_filter.py --timeframe D1 H4 H1 --profile tickmill_relativ

# 17) Derselbe Filter als Risikobudget UEBER dem gelernten Modell, je Fold im
#     Walk-Forward. Vorregistriert: Regel agreement, SMA 200d. Ergebnis:
#     negativ -- keine der acht Varianten schlaegt das Modell ohne Overlay,
#     auch nicht bei Rendite/Maximalverlust. Siehe docs/RESULTS.md.
python scripts/17_overlay.py --timeframe H1 --max-folds 24

# 18) Kostenbewusste Schwelle: handeln nur, wo der Vorteil die Kosten deckt.
#     e = k/(2m) je Bar, hergeleitet statt gewaehlt; gefittet wird genau ein
#     Skalar je Fold. Ergebnis: neutral -- kein Sharpe-Gewinn, gleiches
#     Rendite/Maximalverlust bei 81 statt 100 % Zeit im Markt.
python scripts/18_cost_aware.py --timeframe H1 --max-folds 24

# 19) Seed-Ensemble statt Seed-Auswahl. Anlass: innerhalb einer Konfiguration
#     korreliert Validierungs- mit Test-Sharpe nur mit r = +0,255 (6,5 %
#     erklaerte Varianz, 294 Paare), eine Auswahl waehlt also zu 93,5 % nach
#     Rauschen. Ein Ensemble braucht keine Rangordnung.
#     Ergebnis: vorregistriertes Kriterium NICHT erfuellt -- der Median steigt
#     (-0,40 auf +0,71), aber die Streuung faellt nicht und der Zuwachs kommt
#     ueberwiegend aus Marktkopplung (r mit B&H +0,742 gegen +0,104).
python scripts/05_walkforward.py --timeframe H1 --reward pnl \
    --profile tickmill_relativ --features beide --min-holding 6h \
    --seeds 42 1337 2024 --max-folds 12 --steps 60000 --tag ensemble
python scripts/19_ensemble_report.py \
    artifacts/reports/walkforward_H1_pnl_ensemble.json

# TensorBoard
tensorboard --logdir artifacts/tb

# Tests
python -m pytest tests/ -q
```

## Der gesperrte Out-of-Sample-Block

`walkforward.final_oos.locked: true` sperrt die letzten 15 % der Historie.
`splits.development_range` gibt sie nicht heraus, und
`splits.assert_oos_untouched` bricht ab, wenn ein Fenster hineinreicht. Auf
H1 sind das die Bars 68.956–81.125, also **2025-07-19 bis 2026-12-08**.

Die Freigabe ist einmalig und endgültig: danach ist jede weitere
Modellauswahl auf diesen Daten nicht mehr unverzerrt. Deshalb steht sie
nicht in einem Skriptparameter, sondern erfordert eine Änderung in
`config.yaml`.

## Varianten zählen

Jeder Trainingslauf wird in `artifacts/experiments.jsonl` protokolliert.
Seeds zählen nicht als eigene Variante — mehrere Seeds derselben
Konfiguration sind Wiederholungen einer Hypothese. `scripts/04_train.py`
gibt am Ende die deflationierte Sharpe-Ratio aus: die Wahrscheinlichkeit,
dass das beste Ergebnis nicht bloß der Gewinner einer Lotterie ist. Zur
Orientierung, bei einer Sharpe-Streuung von 0,5 über die Varianten:

| getestete Konfigurationen | annualisierte Sharpe, die reiner Zufall erreicht |
|---|---|
| 5 | 0,60 |
| 20 | 0,95 |
| 100 | 1,27 |
| 1000 | 1,63 |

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
- `docs/OVERFITTING.md` — Variantenzählung, deflationierte Sharpe, Standardfehler
- `docs/PARITY.md` — die drei Paritätsebenen und der EMA-Vorlauf-Befund
- `docs/RUNBOOK_DEMO_LIVE.md` — Freigabeliste, Demo- und Live-Stufen mit Abbruchkriterien
- `docs/COSTS.md` — Kostenprofile mit Quellenangabe je Wert
