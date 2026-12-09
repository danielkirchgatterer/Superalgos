# Look-ahead-Bias und Data Leakage — Prüfung und Findings

Stand: Stufen P0–P4 abgeschlossen. Automatisch geprüft durch 154 Tests,
davon die Leakage-Gegenproben in `tests/test_no_lookahead.py`,
`tests/test_env.py` und `tests/test_splits.py`. Die Liste wird mit jeder
Stufe erweitert.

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

## Gefunden und behoben — Stufe P3/P4

**9. pandas 3.0 speichert Zeitstempel in Mikrosekunden, nicht Nanosekunden.**
Die Rollover-Zählung rechnete mit einem festen Nanosekunden-Faktor. Das
Ergebnis war für jede Bar 0 — **sämtliche Swapkosten wären stillschweigend
verschwunden**, und ein Agent hätte gelernt, Positionen beliebig lange zu
halten. Der Fehler war nicht sichtbar: keine Exception, keine NaN, nur eine
Null, wo eine Eins hingehörte.
→ `rollovers_in_bar` rechnet über Timedelta-Division, einheitenunabhängig.
Verifiziert: `test_exactly_one_swap_over_midnight` und sechs weitere Fälle
über M5, H1, H4, D1 und 8h-Funding.

**10. Rollover-Semantik war um eine Bar verschoben.**
Die erste Fassung zählte Ereignisse im Intervall `(t_i, t_{i+1}]`. Der Swap
hätte dann die Position getroffen, die *vor* der Rollover-Zeit gehalten
wurde, nicht die danach.
→ Gezählt wird jetzt `[t_i, t_{i+1})`, also *innerhalb* der Bar, die
abgerechnet wird. Die H1-Bar 00:00 trägt den Swap, die Bar 23:00 nicht.

**11. Eröffnungskosten fielen aus der Trade-P&L heraus.**
Die Equity-Kurve war korrekt, aber in der Trade-Statistik wurden nur die
Schließkosten verbucht. Winrate und Profit-Faktor waren dadurch zu
optimistisch — also genau die Zahlen, auf die man bei der Modellauswahl
schaut. Zusätzlich wurden bei einer Umkehr Long→Short die Kosten *beider*
Seiten dem geschlossenen Trade zugerechnet.
→ Kosten werden getrennt für Schließen und Öffnen gerechnet und dem jeweils
richtigen Trade zugeordnet. Verifiziert:
`test_trade_accounting_pnl_matches_price_move` und
`test_reversal_trades_double_volume`.

**12. Equity konnte negativ werden.**
Random-Policy-Läufe zeigten Renditen von −105 % und Drawdowns über 100 %.
Ein echtes Konto wird vorher per Margin Call geschlossen.
→ Harter Stop-Out bei Equity ≤ 0, mit auf das vorhandene Kapital begrenzter
aufgezeichneter P&L, damit die Equity-Kurve genau auf 0 endet. Das ist keine
konfigurierbare Risikoregel, sondern Kontorealität. Verifiziert:
`test_recorded_pnl_ends_exactly_at_zero_on_stop_out`.

**13. Auswertungsfrequenz lag unter dem PPO-Rollout.**
`eval_freq_bars: "30d"` ergab auf H1 720 Schritte, der PPO-Rollout ist 2048.
Dasselbe unveränderte Modell wurde dreimal bewertet. Das kostete nicht nur
Rechenzeit: die Early-Stopping-Geduld von 8 Auswertungen entsprach faktisch
2,7 echten Updates, und das Training brach viel zu früh ab.
→ Die Frequenz wird auf ein Vielfaches des Rollouts gerundet und die
Rundung protokolliert.

**14. Drawdown-Stopp machte Agent und Benchmark unvergleichbar.**
Die Benchmarks liefen ohne Risikolimits über den vollen Testzeitraum, der
Agent wurde bei 35 % Drawdown gestoppt. Seine Sharpe, CAGR und sein
Drawdown bezogen sich damit auf einen kürzeren Zeitraum — die Zahlen standen
nebeneinander, ohne vergleichbar zu sein.
→ `evaluate_model` schaltet Drawdown-Stopp, Haltedauer-Limit und
Wochenend-Flat ab, identisch zu `BENCHMARK_OVERRIDES`. Beim **Training**
bleiben die Limits aktiv; dort sind sie Teil des Lernsignals. Ob der Stopp im
Testzeitraum gegriffen hätte, wird über `max_drawdown` gegen
`env.limits.max_drawdown_stop` berichtet.

**15. `turnover_penalty` war drei Größenordnungen zu klein.**
Der Default 0,0005 ergab bei 0,1 Lot eine Strafe von 0,0001
Reward-Einheiten, während die echten Kosten eines Round-Turns bei
ATR-Normalisierung rund 0,07 Einheiten betragen. Die Strafe war wirkungslos.
→ Auf 0,5 kalibriert, mit der Rechnung als Kommentar in `config.yaml`.

## Zusätzlich geprüft und nicht gefunden — Stufe P3

- **Ausführung zum Close(i).** Konstruierter Fall: Close(i) = 100,
  Open(i+1) = 150, Close(i+1) = 150. Der Agent darf aus der Lücke keinen
  Gewinn ziehen (`test_fill_is_next_open_never_current_close`).
- **Kurslücke der falschen Position zugerechnet.** Wer bereits long war,
  nimmt die Lücke mit; wer erst zum Open einsteigt, nicht. Die Differenz
  zwischen beiden Fällen ist exakt die Lücke
  (`test_gap_belongs_to_previous_position`).
- **Reward hängt von späteren Bars ab.** Alle Kurse ab Bar 3 verändern
  lässt die Rewards der Schritte 1 und 2 bitgleich.
- **Beobachtung enthält künftige Features.** Das Fenster endet exakt auf der
  Entscheidungsbar; geprüft gegen die Rohmatrix.
- **Beobachtung verlässt den deklarierten Raum.** Jede Beobachtung liegt in
  `observation_space`, auch nach Positionswechseln.
- **Episode läuft über eine Datenlücke.** Episodenstarts werden nur
  innerhalb eines Segments gezogen, in dem alle Feature-Zeilen gültig sind.
- **Drawdown über 100 %, Rendite unter −100 %.** Nach dem Stop-Out
  ausgeschlossen.

## Befunde 16–19 (gefunden beim Bau von P5)

### 16. Der Eval-Modus deckte nur 65 % des Fensters ab

`min_start_offset` soll die **zufälligen** Episodenstarts im Training von den
Rändern eines Abschnitts wegschieben. Im Eval-Modus wurde er ebenfalls
abgezogen. Auf dem H1-Validierungsfenster bedeutete das: 1.409 von 2.160
Bars gemessen, während die Kennzahlen weiter auf das ganze Fenster
annualisiert wurden.

Die Wirkung war nicht neutral. Buy-and-Hold auf demselben Fenster wurde mit
+14,83 % und Sharpe 2,60 ausgewiesen statt mit +31,29 % und Sharpe 3,81 —
die Messlatte für den Agenten war also um mehr als die Hälfte zu niedrig.
Ein Agent mit Sharpe 1,4 sah damit nach „nicht weit weg" aus, obwohl er
weniger als die Hälfte der Benchmark-Sharpe erreicht.

Behoben; `test_eval_mode_covers_whole_window` und
`test_train_mode_still_respects_min_start_offset` halten beide Seiten fest.

### 17. Purge kürzer als der Feature-Warmup

`walkforward.purge: "3d"` ergibt auf H1 72 Bars, der Feature-Warmup ist aber
128 Bars. Die ersten 56 Bars jedes Fensters griffen per Indikator-Rückschau
noch auf Bars des vorigen Fensters zu.

Das ist **kein** Blick in die Zukunft — die Rückschau geht nach hinten. Es
verletzt aber die Unabhängigkeit der Fenster: ein Testfenster beginnt mit
Features, die das Trainingsfenster mitgeformt hat.

Behoben durch `purge: "warmup"`, das den Abstand an den Warmup des jeweiligen
Timeframes bindet. Ein kürzerer explizit gesetzter Wert erzeugt jetzt eine
Warnung in `Resolved.warnings`.

### 18. Tolerierte Datenlücken innerhalb eines Segments

`max_gap_bars: 3` ließ Lücken von bis zu drei fehlenden Bars innerhalb eines
handelbaren Abschnitts stehen. An jeder dieser Nahtstellen ging ein
Log-Return über vier Stunden als Ein-Stunden-Bewegung in die Features ein,
samt einer entsprechend zu großen True Range. Auf H1 betraf das 22
Nahtstellen.

Behoben durch `max_gap_bars: 0`. Damit wird jede Lücke zur Segmentgrenze.

Der erste Versuch kostete 18 % der nutzbaren Historie, weil
`min_segment_bars` eine ganze Episode pro Abschnitt verlangte und kurze
Abschnitte komplett verwarf. Das Environment kürzt Episoden aber ohnehin auf
das Abschnittsende. Mit `env.episode.min_length` (Standard 22 Tage) als
Untergrenze bleiben **95,0 %** der H1-Historie nutzbar statt 82,3 %, bei
jetzt lückenfreien Abschnitten.

### 19. Early Stopping wählte den Gewinner einer Lotterie

Kein Leakage, aber dieselbe Art von Fehler: ein Ergebnis, das besser aussieht
als es ist. Der Standardfehler einer annualisierten Sharpe-Ratio ist
`sqrt(bars_per_year / n_bars)` — auf dem 90-Tage-Validierungsfenster von H1
sind das **±2,01**. Early Stopping wählte das Maximum aus bis zu 97
Auswertungen; reiner Zufall erreicht dort etwa **+5,08**.

Behoben durch `early_stopping.smoothing: 3`: bewertet wird der Mittelwert der
letzten drei Auswertungen, was das Zufallsmaximum auf +2,92 senkt.
`warn_sharpe_se` schreibt den Standardfehler des konkreten Fensters ins Log.
Ausführlich in `docs/OVERFITTING.md`.

## Befund 20 (gefunden beim Bau von P6)

### 20. Der EA rechnete den MACD auf einer zu kurzen Reihe

Kein Leakage, aber derselbe Fehlertyp: eine stille Abweichung, die keinen
Fehler auslöst. Der erste Ende-zu-Ende-Paritätstest riss mit 168 Bars
Vorlauf 51 von 500 Beobachtungen, größte Abweichung 3.7e-04 auf
`macd_hist_atr`. Alle Formeln waren richtig — zu kurz war die Reihe.

ATR, RSI, Bollinger, SMA-Abstand und Volumen-Z-Score vergessen ihren
Startwert nach `periode` Bars vollständig. Der EMA im MACD nicht: sein
Einfluss klingt nur mit `(1-alpha)^n` ab. Python rechnet auf gut 80.000
Bars, der EA holte `RL_WARMUP_BARS + RL_WINDOW + 16` = 176. Damit hätte der
EA im Strategy Tester und im Livebetrieb eine andere Beobachtung gebildet
als die, auf der die Policy trainiert wurde.

Behoben: `ema_convergence_bars` berechnet den Vorlauf aus der Abklingrate
(484 Bars bei den Standardperioden), `RLBuildObservation` verweigert jede
Beobachtung mit zu wenig Vorlauf, `write_parity_csv` erzwingt ihn. Nach dem
Fix: 0 von 500 Beobachtungen außer Toleranz, größte Abweichung 1.2e-07.
Zwei Tests kürzen den Vorlauf künstlich und belegen, dass der Fehlschlag
auch gemeldet wird.

Vollständig in `docs/PARITY.md`.

## Der ausführbare Audit

`scripts/06_leakage_audit.py` fährt acht Prüfungen auf den **echten** Daten
und der echten Konfiguration, nicht auf synthetischen Reihen. Jede Prüfung
verändert die Zukunft und schaut, ob sich die Vergangenheit mitbewegt.

```
python scripts/06_leakage_audit.py --timeframe M15 M30 H1 H4 D1
```

Stand auf H1, D1 und M15: **alle 8 Prüfungen bestanden.**

| Prüfung | Was sie tut |
|---|---|
| Kausalität der Features | Alle Bars ab 60 % mit Faktor 9 verfälschen; die Features davor müssen bitgleich bleiben |
| Warmup | Vor dem Warmup darf kein Feature einen Wert haben |
| Scaler nur auf Train | Bars nach der Trainingsgrenze verfälschen; Zentrum und Streuung müssen unverändert bleiben |
| Fill zum nächsten Open | Kauf vor einer Kurslücke von +50 % darf den Sprung nicht vereinnahmen |
| Reward ohne Zukunftswissen | Bars ab i+2 verfälschen; die Rewards davor müssen bitgleich bleiben |
| OOS gesperrt | Kein Fenster irgendeines Folds darf in den gesperrten Block reichen |
| Purge zwischen Fenstern | Abstand ≥ konfigurierter Purge, Warnung wenn < Warmup |
| Episoden ohne Lücken | Kein Zeitsprung innerhalb eines handelbaren Abschnitts |

`tests/test_leakage_audit.py` stellt jede Prüfung zusätzlich gegen eine
absichtlich kaputte Variante — ein Audit, der nie etwas findet, wäre
wertlos.

## Offene Risiken der nächsten Stufen

Diese sind **nicht** behoben, weil der Code dafür noch nicht existiert. Sie
stehen hier, damit sie nicht untergehen.

| Risiko | Stufe | Stand |
|---|---|---|
| Ausführung zum Close(t) statt Open(t+1) | P3 | **behoben**, `test_fill_is_next_open_never_current_close` |
| Reward enthält Information späterer Bars | P3 | **behoben**, `test_reward_does_not_depend_on_bar_t_plus_2` |
| Swap pauschal pro Bar statt pro Rollover | P3 | **behoben**, 5 Tests über M5/H1/H4/D1/Funding |
| OOS-Block wird während der Entwicklung berührt | P5 | **behoben**, `test_no_fold_touches_locked_oos` + Audit-Prüfung auf den echten Daten |
| Fold-Überlappung ohne Purge/Embargo | P5 | **behoben**, `purge: "warmup"`, `test_purge_gap_between_windows` |
| Modellauswahl über viele Varianten | P5 | **behoben**, im Walk-Forward-Bericht; Glättung gegen Einzel-Glückstreffer |
| Auswertung deckt nur einen Teil des Fensters ab | P4/P5 | **behoben**, Befund 16 |
| Features rechnen über Datenlücken hinweg | P2 | **behoben**, Befund 18 |
| Statischer Spread unterschätzt Stressphasen | P3/P5 | Stressmultiplikator aktiv; die Sensitivitätsrechnung mit 2× und 3× Spread fehlt noch |
| MQL5 rechnet Features anders (EMA-Initialisierung, StdDev-Divisor) | P6 | **offen** |
| Tick-Volumen des Brokers ≠ Binance-Handelsvolumen — `volume_z` hat live eine andere Verteilung | P5/P6 | **offen** |
| Der Spread-Stressaufschlag nutzt die realisierte Bewegung der Abrechnungsbar | P3 | **bewusst so**: der Agent sieht diese Information nicht, die Kosten werden nur konservativer. Dokumentiert in `env.py` |
