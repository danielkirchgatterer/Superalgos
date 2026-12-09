# Paritaet zwischen Python und MQL5

Der Agent lernt in Python und handelt in MQL5. Beide muessen aus denselben
Bars dieselbe Beobachtung bauen, sonst handelt der EA eine andere Strategie
als die trainierte -- ohne Fehlermeldung, nur mit anderen Zahlen.

Dieses Dokument beschreibt, was nachgewiesen ist, was nicht, und welchen
Fehler der Nachweis gefunden hat.

## Die drei Ebenen

| Ebene | Was geprueft wird | Wo | Automatisiert |
|---|---|---|---|
| 1 | ONNX gegen PyTorch: liefert das exportierte Netz dieselben Logits? | `rlmt5/export_onnx.py::verify_onnx` | ja, bei jedem Export |
| 2 | MQL5-Formeln gegen Python, uebersetzt mit g++ | `tests/test_mql5_compiled.py` | ja, in der Testsuite |
| 3 | MQL5-Formeln gegen Python, uebersetzt mit MetaEditor | `mql5/RLParityTest.mq5` | nein, manuell im Strategy Tester |

Ebene 2 ist kein Nachbau. `tests/mql5_harness/transpile.py` nimmt den echten
`mql5/Include/RLFeatures.mqh`, schreibt nur Deklarationen auf C++ um und
laesst jede Formel unberuehrt. Dass nichts an den Formeln veraendert wurde,
wird ueber die Zahl der Rechenoperationen vor und nach der Umschreibung
geprueft; weicht sie ab, bricht der Build ab. Acht Mutationstests aendern je
eine Formel und erwarten, dass der Vergleich das merkt -- damit ist belegt,
dass der Test nicht blind durchwinkt.

Was Ebene 2 **nicht** beweist: MetaTrader uebersetzt mit seinem eigenen
Compiler und darf Gleitkommaoperationen anders anordnen. Darum Ebene 3.
Ohne Ebene 3 gilt die Paritaet als nicht abgeschlossen.

## Der gefundene Fehler: der EMA hat kein endliches Gedaechtnis

Der erste Durchlauf von Ebene 2 Ende zu Ende schlug fehl:

```
geprueft 500
obs_fehler 51
max_abweichung 3.675203e-04
max_element 6          (macd_hist_atr)
```

Jede einzelne Formel war richtig -- die Einzelfeature-Tests waren gruen, und
alle acht Mutationen wurden gefangen. Der Unterschied lag in der Laenge der
Reihe, auf der gerechnet wurde.

ATR und RSI nutzen die Wilder-Glaettung, Bollinger, SMA-Abstand und
Volumen-Z-Score eine einfache SMA. Alle vergessen ihren Startwert nach
`periode` Bars vollstaendig: was davor lag, kommt in der Rechnung nicht mehr
vor. Deshalb genuegt fuer sie `warmup_bars` = laengstes Indikatorfenster +
Beobachtungsfenster = 128 Bars.

Der EMA im MACD funktioniert anders. Mit `y[0] = x[0]` und
`alpha = 2/(p+1)` klingt der Einfluss des Startwerts nur geometrisch ab, mit
`(1-alpha)^n`, und ist mathematisch nie exakt null:

| EMA-Periode | unter 1e-5 | unter 1e-7 | unter 1e-9 |
|---|---|---|---|
| 12 (MACD fast) | 69 Bars | 96 | 124 |
| 26 (MACD slow) | 150 Bars | 209 | 269 |
| 9 (MACD signal) | 52 Bars | 72 | 93 |

Python rechnet die Features auf der gesamten Historie -- gut 80.000 Bars, der
Startwert ist laengst irrelevant. Die Paritaetsvorlage lieferte MQL5 aber nur
168 Bars Vorlauf mit. Gemessen (Python gegen Python, gleiche Formel, nur
andere Reihenlaenge):

| Vorlauf | groesste Abweichung | betroffenes Feature |
|---|---|---|
| 168 | 1.9e-06 | `macd_atr` |
| 300 | 1.5e-10 | `macd_atr` |
| 500 | 2.5e-12 | `bb_width` (Rundung, nicht EMA) |
| 2000 | 2.2e-12 | `bb_width` |

Die 1.9e-06 auf der MACD-Linie wachsen in der Beobachtung auf 3.7e-04, weil
`macd_hist_atr` die Differenz zweier EMA-Ketten durch den ATR teilt und der
Scaler danach streckt. Damit war die Toleranz von 1e-05 gerissen.

## Was daraus folgt -- und was behoben wurde

Der Fehler lag in der Testvorlage, aber **derselbe Fehler steckte im EA**.
`RLAgentEA.mq5` holte `RL_WARMUP_BARS + RL_WINDOW + 16` = 176 Bars. Der EA
haette also im Livebetrieb und im Strategy Tester denselben abweichenden
MACD berechnet wie die fehlgeschlagene Vorlage. Dass Ebene 2 vorher gruen
war, lag allein daran, dass die Einzelfeature-Tests beiden Seiten denselben
Ausschnitt gaben.

Behoben wurde an vier Stellen:

1. **`ResolvedFeatures.ema_convergence_bars`** (`rlmt5/config.py`) berechnet
   den noetigen Vorlauf aus der Abklingrate statt ihn zu schaetzen: Summe der
   Konvergenzlaengen beider Stufen der MACD-Kette bei Zieltoleranz 1e-12.
   Bei den Standardperioden (26/9) sind das 484 Bars.
   `mql5_bars_needed` = `warmup_bars` + `ema_convergence_bars` = **612 Bars**.
2. **`to_mqh`** exportiert `RL_EMA_WARMUP` und `RL_BARS_NEEDED` nach
   `RLScaler.mqh`. Fehlt das Define, bricht `RLFeatures.mqh` mit `#error` ab,
   statt mit einem alten Header zu handeln.
3. **`RLBuildObservation`** verweigert jede Beobachtung, deren letzte Bar vor
   Index `RL_BARS_NEEDED - 1` liegt. Vorher reichte es, dass kein Feature
   `EMPTY_VALUE` war -- und das ist schon ab Bar 95 der Fall. Genau diese
   Luecke machte die stille Abweichung moeglich.
   `RLAgentEA.mq5` verlangt entsprechend `RL_BARS_NEEDED + 16` Bars.
4. **`write_parity_csv`** zieht den Vorlauf selbst aus `resolved` und hebt
   einen zu kleinen Wunschwert an. Reicht die Historie nicht, wirft sie einen
   Fehler statt stillschweigend zu kuerzen.

Ergebnis nach dem Fix, derselbe Export, dieselben 500 Referenzbars:

```
warmup 95
geprueft 500
uebersprungen 0
obs_fehler 0
max_abweichung 1.220203e-07
```

Das ist Faktor 3000 unter der Toleranz.

## Der Gegenbeweis

Ein Paritaetstest, der nur gruen ist, beweist wenig. Darum kuerzen zwei
Tests den Vorlauf kuenstlich und pruefen, dass der Fehlschlag auch gemeldet
wird:

| Vorlauf | geprueft | uebersprungen | obs_fehler | Exitcode |
|---|---|---|---|---|
| 644 (voll) | 500 | 0 | 0 | 0 |
| 168 | 57 | 443 | 0 | 1 |
| 68 | 0 | 500 | 0 | 1 |

Entscheidend ist die mittlere Zeile. Vor dem Fix lieferte dieser Vorlauf
"500 geprueft, 51 Fehler" -- MQL5 rechnete falsch weiter. Jetzt verweigert es
443 Beobachtungen und rechnet die restlichen 57 richtig. Das ist das
Verhalten, das der EA im Livebetrieb braucht: lieber nicht handeln als auf
einer Beobachtung handeln, die er nicht korrekt bilden kann.

`obs_fehler == 0` allein gilt deshalb nicht als Paritaet. Sowohl
`parity_main.cpp` (Exitcode) als auch `RLParityTest.mq5` ("Paritaet NICHT
belegt") werten uebersprungene Zeilen als Fehlschlag, weil der Test ueber
die betroffenen Bars nichts aussagt.

## Die 95 gegen 128

Der Harness meldet `warmup 95`, waehrend `RL_WARMUP_BARS` 128 ist. Das ist
kein Fehler, sondern eine echte Asymmetrie: Python setzt die ersten
`warmup_bars` Zeilen hart auf NaN, MQL5 liefert ab Bar 95 Zahlen, weil die
laengste Indikatorperiode 96 Bars ist (`volume_z`) und das Rollfenster erst
bei der Beobachtung dazukommt. Praktisch spielt es keine Rolle, weil
`RLBuildObservation` seit dem Fix ohnehin 612 Bars verlangt. Dokumentiert
wird es, weil die Zahl im Testprotokoll auftaucht und sonst wie ein
Widerspruch aussieht.

## Ebene 3 ausfuehren

1. `scripts/07_export_onnx.py --timeframe H1 --reward <variante> --profile <profil>`
2. `artifacts/onnx/RLScaler.mqh` nach `MQL5/Include/`,
   `mql5/Include/RLFeatures.mqh` ebenfalls nach `MQL5/Include/`
3. `<name>.bars.csv` und `<name>.expect.csv` nach `MQL5/Files/`
4. `mql5/RLParityTest.mq5` kompilieren und im Strategy Tester starten
5. Erwartet wird `ERGEBNIS: Paritaet bestaetigt`. Jede andere Ausgabe heisst:
   der EA darf nicht laufen.

Der Test liest die Bars aus `bars.csv` und nicht aus dem Chart. Das ist
Absicht: die Bars des Brokers weichen von den Trainingsdaten ab, ein Test
auf Chartdaten wuerde also Datenunterschiede messen statt Formeln. Der
Unterschied zwischen Broker-Bars und Trainingsdaten ist ein eigenes Risiko
und in `docs/LEAKAGE_FINDINGS.md` als offener Punkt gefuehrt.
