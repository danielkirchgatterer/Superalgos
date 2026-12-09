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

## P3 — Environment *(offen)*

`Discrete(3)` Long/Flat/Short. Kostenmodell aus dem Profil: Spread (halb je
Seite), Kommission, Slippage, Swap/Funding mit echter Rollover-Logik über
Zeitstempel. Reward-Varianten `pnl`, `diff_sharpe`, `penalized`.
Episodenstarts zufällig innerhalb der Segmente.

**Kriterium:** Ein Test weist nach, dass eine Aktion auf Bar `t` zum
Open von `t+1` gefüllt wird und niemals zum Close von `t`. Ein zweiter
Test weist nach, dass ein Round-Turn genau die aus dem Profil erwarteten
Kosten erzeugt (von Hand nachgerechnet). Ein dritter, dass Swap nur bei
Überschreiten der Rollover-Zeit anfällt.

## P4 — Training *(offen)*

PPO, mehrere Seeds, TensorBoard, Early Stopping auf dem Validierungsfenster.

**Kriterium:** Ein Lauf über wenige Tausend Schritte terminiert, erzeugt
TensorBoard-Logs und ein ladbares Modell; Early Stopping greift auf einem
künstlich verschlechterten Validierungsfenster.

## P5 — Validierung *(offen, wichtigste Stufe)*

Rolling Walk-Forward mit Purge/Embargo zwischen Train, Val und Test.
Finaler OOS-Block über `walkforward.final_oos.locked` gesperrt; jede Routine
schließt ihn aus, solange das Flag steht. Benchmarks Buy-and-Hold und
Random-Policy über mehrere Seeds mit Konfidenzband. Kennzahlen TF-korrekt
annualisiert. `leakage_audit.py` prüft aktiv. `experiment_log.py` zählt
getestete Varianten und berechnet eine Multiple-Testing-Korrektur.

**Kriterium:** Ein Test weist nach, dass kein Index des OOS-Blocks in
irgendeinem Trainings- oder Validierungsfenster auftaucht. Ein zweiter, dass
die Folds sich nicht überlappen und der Purge-Abstand eingehalten wird. Der
Abschlussbericht nennt Agent, Buy-and-Hold und Random-Policy nebeneinander.

## P6 — Export nach MT5 *(offen)*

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
