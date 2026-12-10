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

## Der zweite Merkmalssatz: zwei Fehler, bevor die Paritaet hielt

Der Walk-Forward hat gezeigt, dass der erste Merkmalssatz allein unter
seinem eigenen Buy-and-Hold liegt und der positive Befund an den zehn
Features des zweiten Satzes haengt (`docs/RESULTS.md`). Damit war die
MQL5-Seite nicht optional: ohne sie waere der Export eine Attrappe, die
andere Zahlen in dieselbe Policy schiebt.

Beim Nachziehen fielen zwei Fehler auf, die beide erst durch den Vergleich
sichtbar wurden.

**`RLSma` zerstoerte seine laufende Summe.** Die Funktion addierte und
subtrahierte stur, ohne auf `EMPTY_VALUE` zu achten. `EMPTY_VALUE` ist
`DBL_MAX`; nach dem ersten leeren Wert war die Summe unendlich, und
`DBL_MAX` wieder abzuziehen gibt die verlorenen Stellen nicht zurueck. Fuer
den ersten Satz fiel das nie auf, weil `RLSma` dort nur auf Kurse und
Volumen lief -- Reihen ohne leere Werte. `atr_regime` wendet es auf den ATR
an, und der beginnt mit `periode - 1` leeren Werten. Ergebnis: die Spalte
kam durchgehend leer heraus. Die Summe beginnt nun an jedem leeren Wert neu,
wie `pandas.rolling(min_periods=period)`; `RLRollingStd` prueft sein Fenster
ebenso.

Das war fail-safe, nicht fail-silent: eine leere Spalte laesst
`RLBuildObservation` die Beobachtung verweigern, der EA haette nicht
gehandelt. Gefunden hat es aber erst der Vergleich, nicht der Code.

**Das Testharness lieferte Mikrosekunden statt Sekunden.** `astype("int64")`
auf einen `datetime64[us]`-Index ergibt Mikrosekunden; die Division durch
1e9 war damit um Faktor 1000 daneben. Folge: `hour_sin`, `hour_cos`,
`dow_sin` und `dow_cos` waren im Harness konstant. Konstante Spalten stimmen
auf beiden Seiten ueberein, ohne dass etwas geprueft ist -- darum prueft
`test_time_features_are_not_constant` jetzt zusaetzlich, dass sich diese
vier Werte ueberhaupt bewegen und in `[-1, 1]` liegen.

Stand danach, Ebene 2: alle zwanzig Features auf 4.000 echten H1-Bars, jede
Spalte einzeln benannt, groesste Abweichung unter 1e-9; dazu die
Zeile-fuer-Zeile-Nachbildung auf M15, H1 und H4. Ebene 2 auf dem echten
Export mit zwanzig Features: 500 Beobachtungen geprueft, 0 uebersprungen,
0 ausser Toleranz, groesste Abweichung 2,35e-07.

## Serverzeit gegen UTC

`hour_sin/cos` und `dow_sin/cos` lesen den Zeitstempel der Bar. Python nimmt
den UTC-Index der Binance-Daten, MQL5 nimmt `rates[].time` -- und das ist
**Serverzeit des Brokers**, nicht UTC. Tickmill liegt je nach Jahreszeit auf
UTC+2 oder UTC+3. Unbehandelt waeren diese vier Features gegenueber dem
Training um zwei bis drei Stunden verschoben.

Der Paritaetstest faellt darauf nicht herein und findet es auch nicht: er
liest die Zeitstempel aus `bars.csv`, und die stehen in UTC. Das gilt fuer
Ebene 2 und Ebene 3 gleichermassen. Gefunden werden kann es nur durch
Nachdenken oder im Livebetrieb.

Behandelt wird es im EA. `OnInit` bestimmt den Versatz aus
`TimeCurrent() - TimeGMT()`, rundet auf eine halbe Stunde (Brokerversatz ist
immer ein glattes Vielfaches davon, `TimeGMT` kann um Sekunden schwanken)
und zieht ihn in `OnTick` von jedem `rates[].time` ab. Zwei Inputs:

* `InpTimeFeaturesUtc` (Standard `true`) schaltet die Umrechnung.
* `InpServerUtcOffsetHours` (Standard `-99` = messen) gibt den Versatz
  vor, wenn die Messung nicht taugt.

Die Messung taugt nicht immer: im Strategy Tester ist `TimeGMT()`
modelliert und kann 0 ergeben. Der EA protokolliert dann eine Warnung --
**ein Testerlauf mit gemessenem Versatz 0 rechnet mit Serverzeit.** Fuer
einen Testerlauf auf Brokerdaten gehoert `InpServerUtcOffsetHours` darum
von Hand gesetzt, auf den Versatz, den der Broker in diesem Zeitraum hatte.

Was damit nicht geloest ist: ein Broker, der seinen Versatz mitten im
Zeitraum aendert (Sommerzeit), bekommt in einem langen Testerlauf einen
festen Wert verpasst. Im Livebetrieb stimmt es, weil `OnInit` bei jedem
Start neu messen kann; im Tester bleibt eine Unschaerfe von einer Stunde auf
genau diesen vier Features. `RLParityTest.mq5` rechnet bewusst ohne
Versatz -- `bars.csv` ist UTC, ein Versatz dort wuerde einen Fehler melden,
wo keiner ist.

## Die 95 gegen 128

Der Harness meldet einen kleineren `warmup` als `RL_WARMUP_BARS`: 95 gegen
128 beim ersten Merkmalssatz, 348 gegen 382 bei allen zwanzig Features. Das
ist kein Fehler, sondern eine echte Asymmetrie: Python setzt die ersten
`warmup_bars` Zeilen hart auf NaN, MQL5 liefert fruehere Zahlen, weil es nur
die laengste Indikatorperiode abwartet (`volume_z` mit 96, `atr_regime` mit
336 plus ATR-Vorlauf) und das Rollfenster erst bei der Beobachtung
dazukommt. Praktisch spielt es keine Rolle, weil
`RLBuildObservation` seit dem Fix ohnehin 612 Bars verlangt. Dokumentiert
wird es, weil die Zahl im Testprotokoll auftaucht und sonst wie ein
Widerspruch aussieht.

## Ebene 3 ausfuehren

1. `scripts/07_export_onnx.py --timeframe H1 --reward <variante> --profile <profil> --features <v1|beide>`
   (`--features` muss dasselbe sein wie im Training, sonst bricht der Export
   mit der Portabilitaetspruefung ab)
2. `artifacts/onnx/RLScaler.mqh` nach `MQL5/Include/`,
   `mql5/Include/RLFeatures.mqh` ebenfalls nach `MQL5/Include/`
3. `<name>.bars.csv` und `<name>.expect.csv` nach `MQL5/Files/`
4. `mql5/RLParityTest.mq5` kompilieren und im Strategy Tester starten
5. Erwartet wird `ERGEBNIS: Paritaet bestaetigt`. Jede andere Ausgabe heisst:
   der EA darf nicht laufen.
6. Fuer einen EA-Lauf im Tester (nicht fuer den Paritaetstest):
   `InpServerUtcOffsetHours` auf den Versatz des Brokers im Testzeitraum
   setzen. Bleibt er bei `-99`, kann die Messung im Tester 0 ergeben, und
   die vier Zeitfeatures rechnen mit Serverzeit. Der EA warnt im Protokoll.

Der Test liest die Bars aus `bars.csv` und nicht aus dem Chart. Das ist
Absicht: die Bars des Brokers weichen von den Trainingsdaten ab, ein Test
auf Chartdaten wuerde also Datenunterschiede messen statt Formeln. Der
Unterschied zwischen Broker-Bars und Trainingsdaten ist ein eigenes Risiko
und in `docs/LEAKAGE_FINDINGS.md` als offener Punkt gefuehrt.
