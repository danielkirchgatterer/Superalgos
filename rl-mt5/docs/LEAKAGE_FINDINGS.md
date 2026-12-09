# Look-ahead-Bias und Data Leakage — Prüfung und Findings

Stand: Stufe P0–P2 abgeschlossen. Automatisch geprüft durch
`tests/test_no_lookahead.py` (18 Tests) und `tests/test_data_quality.py`
(15 Tests). Die Liste wird mit jeder Stufe erweitert.

## Gefunden und behoben

**1. Resampling verschiebt Bars in die Zukunft.**
Pandas' `resample` beschriftet Intervalle standardmäßig mit dem *rechten*
Rand. Eine H1-Bar mit Zeitstempel 11:00 hätte dann die Minuten 10:00–10:59
enthalten. MT5 beschriftet mit dem linken Rand. Ungeprüft übernommen hätte
jedes Feature Daten einer Stunde gezeigt, die zu diesem Zeitstempel noch
nicht abgeschlossen war.
→ `resample_ohlcv` setzt `label="left", closed="left"`. Verifiziert:
`test_resample_timestamp_is_interval_start` prüft Open, High, Low, Close und
Volumen der ersten Bar einzeln gegen die zugrundeliegenden Minuten.

**2. Unvollständige Aggregate sehen wie echte Bars aus.**
Liegen am Rand einer Lücke nur zehn Minutenbars, erzeugt `resample` daraus
eine vollwertige H1-Bar. Der Agent würde sie handeln; live gibt es sie nie.
→ Aggregate aus weniger als 50 % der erwarteten Minutenbars werden verworfen
und gezählt (`ResampleReport.incomplete_bars`, 1–12 Bars je Timeframe).

**3. Binance hat die Timestamp-Einheit gewechselt.**
Archive vor 2025 verwenden Millisekunden, danach Mikrosekunden. Eine
feste Annahme hätte alle Daten ab 2025 um den Faktor 1000 falsch datiert und
sie in der Sortierung an eine völlig andere Stelle gesetzt.
→ `_parse_timestamp_unit` bestimmt die Einheit je Datei aus der
Größenordnung.

**4. Indikatoren liefern vor dem Warmup verzerrte Zahlen, nicht NaN.**
MACD und `log_return` sind rechnerisch ab Bar 1 definiert, aber ihre
EMA-Initialisierung verfälscht die ersten rund 35 Werte. Als Feature wären
das Zahlen, die der EA nach einem Neustart nie in dieser Form sieht.
→ `compute_features` setzt alle Zeilen vor `warmup_bars` hart auf NaN.
`warmup_bars` ist das längste Indikatorfenster plus das Rollfenster.
Verifiziert: `test_warmup_is_nan_not_filled`.

**5. Scaler-Fit über die Trainingsgrenze hinaus.**
Der häufigste stille Leakage-Pfad: Normalisierung über die gesamte Historie.
→ `ScalerCfg.fit_on` kennt nur den Wert `train_only`; es gibt keine
Alternative im Schema. Jeder `FeatureScaler` speichert `fit_start`,
`fit_end` und `fit_rows` mit und schreibt sie in das JSON für den EA.
Verifiziert: `test_scaler_fit_ignores_data_after_fit_window` verfünfzigfacht
alle Werte nach der Grenze; Zentrum und Skala bleiben bitgleich.

**6. Ausreißerbereinigung glättet die Welt.**
Flash-Crashes aus den Daten zu entfernen, erzeugt einen Markt, der freundlicher
ist als der echte, und ein Modell, das genau in den Momenten versagt, die
zählen.
→ Ausreißer werden in `is_outlier` markiert, nie entfernt. Verifiziert:
`test_outliers_are_flagged_not_removed`.

**7. Episoden und Feature-Fenster laufen über Lücken.**
Ein Rollfenster über eine 34-Bar-Lücke erzeugt einen Return, den es am Markt
nie gab.
→ Lücken über `max_gap_bars` erzeugen harte Segmentgrenzen
(`QualityReport.segments`). P3 wird Episodenstarts ausschließlich innerhalb
eines Segments ziehen.

**8. Division durch Null erzeugt Inf statt NaN.**
Bei flachen Bars ist die ATR 0; `(high-low)/ATR` wäre `inf` und würde durch
den Scaler zu einem extremen, aber endlichen Wert geclippt.
→ Nullwerte werden vor jeder Division zu NaN, `inf` wird explizit zu NaN
ersetzt, und solche Zeilen fallen aus `valid_mask`.

## Zusätzlich geprüft und nicht gefunden

- **Preisniveau-Abhängigkeit.** Alle Kurse verzehnfachen ändert kein Feature
  (`test_no_feature_contains_absolute_price`, Toleranz 1e-9). Ein Modell, das
  implizit „BTC über 60.000 heißt Blase" lernt, ist auf neuen Niveaus wertlos.
- **Kausalität jedes Indikators einzeln.** ATR, RSI, MACD-Linie,
  MACD-Signal, SMA, Bollinger, Z-Score, EMA, Wilder: Kurse ab der Hälfte
  verändern lässt alle Werte davor bitgleich.
- **Kausalität auf echten Daten.** `scripts/02_inspect_features.py`
  verneunfacht die letzten 30 % der geladenen Historie und vergleicht die
  Features davor bitweise. Auf H1 und D1 bestanden.
- **Abschneiden der Zukunft.** Features auf den ersten 600 Bars sind
  identisch zu den ersten 600 Zeilen der Features auf allen Bars.
- **Feature-Reihenfolge.** Fest in `FEATURE_ORDER`, Teil des ONNX-Vertrags.
  Eine Umsortierung würde den EA stillschweigend falsche Spalten füllen.

## Offene Risiken der nächsten Stufen

Diese sind **nicht** behoben, weil der Code dafür noch nicht existiert. Sie
stehen hier, damit sie nicht untergehen.

| Risiko | Stufe | Geplante Gegenprobe |
|---|---|---|
| Ausführung zum Close(t) statt Open(t+1) — der klassische Ein-Bar-Vorsprung | P3 | Test: Fill-Preis muss exakt `open[t+1]` sein; ein auf Close(t) gefüllter Trade muss den Test brechen |
| Reward enthält Information der Bar, auf der entschieden wurde | P3 | Test: Reward von Schritt `t` darf sich nicht ändern, wenn Bar `t+2` verändert wird |
| Swap/Funding wird pauschal pro Bar statt pro überschrittener Rollover-Zeit berechnet | P3 | Test: Position über 3 Stunden auf H1 zahlt keinen Swap, über Mitternacht genau einen |
| Statischer Spread ist optimistisch; echter Spread weitet sich genau dann, wenn der Agent handeln will | P3 | Stressmultiplikator im Profil; Sensitivitätsrechnung mit 2× und 3× Spread im Abschlussbericht |
| OOS-Block wird während der Entwicklung berührt | P5 | Test: kein Index des OOS-Blocks in irgendeinem Train- oder Val-Fenster, solange `locked: true` |
| Fold-Überlappung ohne Purge/Embargo | P5 | Test: Abstand zwischen Train-Ende und Val-Beginn ≥ `purge`; Folds disjunkt |
| Modellauswahl über viele Varianten erzeugt einen Sieger durch Zufall | P5 | `experiment_log.py` zählt jede getestete Kombination; Multiple-Testing-Korrektur im Bericht |
| MQL5 berechnet Features anders als Python (EMA-Initialisierung, StdDev-Divisor) | P6 | Paritätstest über Referenzvektoren, Toleranz 1e-5, Abweichung je Feature dokumentiert |
| Tick-Volumen des Brokers ≠ Handelsvolumen von Binance — `volume_z` hat live eine andere Verteilung | P5/P6 | Walk-Forward auf MT5-Daten wiederholen; falls `volume_z` instabil, abschalten und erneut bewerten |
