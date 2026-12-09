# Projektplan

Jede Stufe hat ein Akzeptanzkriterium. Eine Stufe gilt erst als fertig, wenn
das Kriterium mit ausführbarem Code belegt ist, nicht mit einer Behauptung.

## P0 — Config und TF-Abstraktion *(fertig)*

TF-Registry in `config/timeframes.yaml`; `bars_per_day` und `bars_per_year`
werden aus `minutes` berechnet, nicht hart kodiert. Zeitangaben in der Config
sind entweder Bars (`int`) oder Kalenderzeit (`"90d"`) und werden in
`Config.resolved` einmal zentral in Bars aufgelöst.

`features.period_mode` steuert, ob Indikatorperioden über Timeframes konstant
in Bars bleiben (`bars`, Default) oder denselben Kalenderzeitraum abdecken
(`time`). Im `time`-Modus kann eine Periode unter die Auflösung des
Timeframes fallen; das wird als Warnung gemeldet, nicht still geklemmt.

**Kriterium erfüllt:** `tests/test_timeframe.py` — 24 Tests. 90 Tage ergeben
25.920 M5-Bars, 2.160 H1-Bars, 90 D1-Bars; die Annualisierung von H1 ist
exakt √24-mal die von D1.

## P1 — Daten *(fertig)*

Zwei Quellen (`binance_vision`, `mt5`) hinter einer Schnittstelle.
Resampling mit MT5-Konvention: Bar-Zeitstempel ist der Intervallbeginn
(`label="left"`, `closed="left"`). Qualitätsreport mit Lücken, Duplikaten,
OHLC-Verletzungen, nicht-positiven Preisen, flachen Bars und
ATR-relativen Return-Ausreißern. Lücken über `max_gap_bars` erzeugen harte
Segmentgrenzen.

**Kriterium erfüllt:** `tests/test_data_quality.py` — 15 Tests.
9,3 Jahre BTCUSDT geladen, Reports unter `artifacts/data/quality_*.json`,
Befund in `docs/DATA.md`.

## P2 — Features *(fertig)*

Nur preisunabhängige, normalisierte Features. Eigene kausale
Indikatorimplementierungen mit dokumentierter Rekursion, damit der MQL5-EA
sie bitnah nachbauen kann. Scaler fittet ausschließlich auf Trainingsdaten
und speichert seine Fit-Zeitgrenze mit.

**Kriterium erfüllt:** `tests/test_no_lookahead.py` — 18 Tests, darunter:
Kurse ab einem Zeitpunkt verändern lässt jedes Feature davor bitgleich;
Preisniveau verzehnfachen ändert kein Feature; Warmup ist NaN, nicht gefüllt.

## P3 — Environment *(fertig)*

`Discrete(3)` Long/Flat/Short. Kostenmodell aus dem Profil: Spread (halb je
Seite, mit Stressaufschlag in heftigen Bars), Kommission je Lot oder als
Prozent des Nominalvolumens, Slippage, Swap mit echter Rollover-Logik über
Zeitstempel und Tickmills Freitagen, Perpetual-Funding mit umgekehrtem
Vorzeichen für Shorts. Reward-Varianten `pnl`, `diff_sharpe`, `penalized`.
Harter Stop-Out bei Equity ≤ 0. Episodenstarts zufällig innerhalb der
Segmente; deterministischer `eval`-Modus für Backtests.

**Kriterium erfüllt:** `tests/test_env.py` — 31 Tests. Darunter:

- Fill zum Open(i+1): Close(i) = 100, Open(i+1) = 150, Close(i+1) = 150 →
  der Agent darf aus der Lücke keinen Gewinn ziehen.
- Round-Turn-Kosten Tickmill von Hand nachgerechnet: 0,1 · (24,9/2 + 5) · 2
  = 3,49 USD.
- Umkehr Long→Short handelt 0,20 Lot, nicht 0,10.
- Position über drei Mittagsstunden auf H1 zahlt keinen Swap, über
  Mitternacht genau einen in der korrekten Höhe.
- Tickmill: erste fünf Nächte frei, ab der sechsten Swap; Zähler
  beginnt bei neuer Position neu.
- Reward von Schritt `i` unverändert, wenn alles ab Bar `i+2` verändert wird.

## P4 — Training *(fertig)*

PPO, mehrere Seeds, TensorBoard, Early Stopping auf echten
Trading-Kennzahlen statt auf dem mittleren Episoden-Reward: in festen
Abständen läuft ein vollständiger deterministischer Backtest auf dem
Validierungsfenster, bewertet wird `sharpe` oder `net_return`. Die
Auswertungsfrequenz wird auf ein Vielfaches des PPO-Rollouts gerundet, sonst
wird dasselbe unveränderte Modell mehrfach bewertet und die
Early-Stopping-Geduld verbraucht sich ohne neue Information.

Das Validierungsfenster ist so lang wie `walkforward.val_window` — dieselbe
Länge, mit der später im Walk-Forward validiert wird.

**Kriterium erfüllt:** Läufe terminieren, erzeugen TensorBoard-Logs,
ein ladbares Bestmodell und einen JSON-Bericht mit der vollständigen
Auswertungshistorie. Early Stopping greift nachweislich (siehe
`artifacts/reports/train_*.json`).

Zusätzlich fertig, obwohl in P5 verortet: `rlmt5/splits.py` mit OOS-Sperre,
Purge und Walk-Forward-Folds (`tests/test_splits.py`, 15 Tests) und
`rlmt5/experiment_log.py` mit Variantenzähler und deflationierter
Sharpe-Ratio (`tests/test_experiment_log.py`, 11 Tests).

## P5 — Validierung *(teilweise, wichtigste Stufe)*

**Schon fertig:** Fold-Logik, OOS-Sperre und Purge (`splits.py`);
Benchmarks Buy-and-Hold (mit und ohne Kosten) und Random-Policy über
mehrere Seeds mit Quantilen (`benchmarks.py`); Kennzahlen TF-korrekt
annualisiert (`metrics.py`); Variantenzähler mit deflationierter
Sharpe-Ratio (`experiment_log.py`).

Benchmarks und Agentenauswertung laufen beide **ohne** Risikolimits, damit
ihre Kennzahlen denselben Zeitraum abdecken und vergleichbar sind; beim
Training bleiben die Limits aktiv.

**Jetzt auch fertig:** `rlmt5/walkforward.py` und
`scripts/05_walkforward.py` fahren den rollierenden Walk-Forward über alle
24 H1-Folds, je Fold mit frisch auf dem Trainingsfenster gefittetem Scaler,
Modellauswahl ausschließlich auf dem Validierungsfenster und **genau einer**
Messung auf dem Testfenster, direkt neben Buy-and-Hold (mit und ohne Kosten)
und der Zufallsverteilung desselben Fensters.
`rlmt5/leakage_audit.py` und `scripts/06_leakage_audit.py` fahren acht
Prüfungen auf den echten Daten; `tests/test_leakage_audit.py` stellt jede
gegen eine absichtlich kaputte Variante.

**Noch offen:** die Spread-Sensitivitätsrechnung (2× und 3×) und der
Abschlussbericht über alle Timeframes (`run_multi_tf.py`).

**Kriterium:** Ein Test weist nach, dass kein Index des OOS-Blocks in
irgendeinem Trainings- oder Validierungsfenster auftaucht (erfüllt:
`test_no_fold_touches_locked_oos`). Ein zweiter, dass die Folds sich nicht
überlappen und der Purge-Abstand eingehalten wird (erfüllt:
`test_purge_gap_between_windows`). Der Abschlussbericht nennt Agent,
Buy-and-Hold und Random-Policy nebeneinander — offen.

## P6 — Export nach MT5 *(teilweise)*

**Fertig:** `rlmt5/export_onnx.py` und `scripts/07_export_onnx.py`.
Exportiert wird nur der deterministische Entscheidungsweg,
`obs (1, n_obs) float32 -> logits (1, 3) float32`. Dass das Netz Logits und
nicht gleich die Aktion liefert, ist Absicht: der EA kann damit einen
Mindestabstand zwischen bester und zweitbester Aktion verlangen und sonst
flach bleiben.

Der Export erzeugt zusätzlich das Manifest (Perioden, Fenster,
Featurereihenfolge, Fingerprint), `RLScaler.mqh` mit Zentrum und Streuung
des Scalers und eine Paritätsvorlage mit 500 Referenzvektoren aus echten
Bars — Beobachtung und Aktion je Bar. Ohne diese Vektoren wäre „der EA
rechnet dieselben Features" eine Behauptung.

Gemessen: max. Abweichung ONNX gegen PyTorch **1,04e-07** über 512
Beobachtungen, **0** abweichende Aktionen.

Ein Befund dabei: der torch-Exporter legt die Gewichte ab einer Schwelle in
eine Nebendatei `<name>.onnx.data`. `onnxruntime` findet sie lokal,
MetaTrader lädt aber nur die genannte Datei — das Modell wäre erst im
Strategy Tester ausgefallen. `_inline_external_data` zieht alles in eine
Datei, `assert_single_file` prüft es, und
`test_export_is_a_single_file` hält es fest.

**Noch offen:** der EA selbst (`mql5/RLAgentEA.mq5`),
`Include/RLFeatures.mqh` mit identischer Featureberechnung, der
Paritätstest in MQL5 und `docs/PARITY.md`.

## P6 — ursprüngliche Beschreibung

ONNX-Export der deterministischen Policy. MQL5-EA mit identischer
Feature-Berechnung; Scaler als generiertes Include. Paritätstest über
exportierte Referenzvektoren.

**Kriterium:** Für `export.parity.reference_bars` Bars stimmen die
Feature-Vektoren aus Python und aus dem EA bis `tolerance_feature` überein,
und die abgeleiteten Aktionen stimmen zu 100 % überein. Abweichungen werden
in `docs/PARITY.md` je Feature dokumentiert.

## P7 — Paper/Live *(offen)*

Demo-Betrieb über 2–4 Wochen oder mehr als 20 Signale, Signal-Logging,
Abgleich der Live-Kennzahlen gegen die Walk-Forward-Erwartung. Danach live
mit 10–25 % der geplanten Größe und harten Limits.

**Kriterium:** Runbook mit Freigabekriterien, die vor dem ersten Live-Trade
erfüllt sein müssen.
