# Runbook: Demo und Live

Dieses Dokument ist eine Checkliste mit Abbruchkriterien, kein Zeitplan. Jede
Stufe hat Bedingungen, die vorher erfuellt sein muessen, und Bedingungen, bei
denen abgeschaltet wird. Beides ist vorher festzulegen -- nachher findet man
immer einen Grund weiterzumachen.

## Stufe 0: Freigabe fuer die Demo

Alle Punkte muessen erfuellt sein. Ein nicht erfuellter Punkt ist kein
"spaeter nachholen", sondern ein Stopp.

| # | Bedingung | Pruefung | Status |
|---|---|---|---|
| 0.1 | Walk-Forward ueber alle Folds gerechnet, nicht nur einen Ausschnitt | `artifacts/reports/walkforward_<TF>_<reward>.json`, `summary.n_folds` | erfuellt (24 Folds, 3 Varianten) |
| 0.2 | Agent schlaegt Buy-and-Hold nach Kosten in der Mehrheit der Folds | `folds_beating_buy_hold > n_folds/2` | **nicht erfuellt** (3 bis 5 von 24; im TF-Vergleich 0 von 15 Kombinationen) |
| 0.3 | Agent schlaegt das 95-Prozent-Quantil der Zufallspolicy in der Mehrheit der Folds | `folds_beating_random_p95` | erfuellt (20 bis 23 von 24), sagt aber wenig: die Zufallspolicy liegt bei Sharpe um -20 |
| 0.4 | Deflationierte Sharpe ueber 0.95 bei der Zahl getesteter Varianten | `scripts/13_overfitting_report.py` | **nicht erfuellt** (0.033 bei 70 Varianten; Latte +2.206, bester gemessener Median +1.452) |
| 0.5 | Vorteil haelt bei doppeltem Spread | `scripts/08_spread_sensitivity.py` | **nicht erfuellt**; der Null-Kosten-Lauf zeigt zudem, dass auch ohne Kosten nur Muenzwurf gegen Buy-and-Hold herauskommt (11 bis 12 von 24) |
| 0.6 | Leakage-Audit ohne Befund der Stufe "fehler" | `scripts/06_leakage_audit.py` | erfuellt zum Zeitpunkt des letzten Laufs |
| 0.7 | Paritaet Ebene 2 (g++) gruen | `pytest tests/test_mql5_compiled.py` | erfuellt, auch mit allen zwanzig Features: 500 Beobachtungen, 0 ausser Toleranz, max. 2,35e-07 |
| 0.8 | Paritaet Ebene 3 (MetaEditor, Strategy Tester) gruen | `mql5/RLParityTest.mq5` | **offen** |
| 0.9 | Walk-Forward auf Broker-Bars wiederholt, nicht nur auf Binance-Daten | `scripts/01_fetch_data.py --source mt5` | **offen** |
| 0.10 | Gesperrter OOS-Block genau einmal gemessen, danach wieder gesperrt | `artifacts/reports/final_oos.json` | **erledigt** (2026-12-10), Ergebnis negativ: Agent -1,43 Sharpe / -86,8 % gegen Buy-and-Hold -1,29 / -83,3 %, dauerhaft short +1,34 / +60,4 % |
| 0.11 | Zeitversatz des Brokers fuer die vier Zeitfeatures bestimmt und im EA gesetzt | `InpServerUtcOffsetHours`, Protokollzeile "Zeitfeatures: Versatz" | **offen**, siehe unten |
| 0.12 | Modell und Export stammen aus demselben Merkmalssatz | `manifest.n_features` gegen `--features` des Trainings | erfuellt (20 Features, Export bricht sonst ab) |
| 0.13 | Das Modell, das freigegeben wird, ist dasselbe, mit dem der Vorteil gemessen wurde | Fingerprint im Manifest gegen den Bericht, der 0.2 belegt | **nicht erfuellt**, siehe unten |

### Zu 0.11: der Zeitversatz

`hour_sin/cos` und `dow_sin/cos` lesen die Oeffnungszeit der Bar. Trainiert
wurde auf UTC, der Broker liefert Serverzeit -- bei Tickmill UTC+2 oder
UTC+3. Der EA rechnet das um (`InpTimeFeaturesUtc`, Standard `true`) und
misst den Versatz selbst. **Im Strategy Tester kann die Messung 0 ergeben**,
weil `TimeGMT()` dort modelliert ist; der EA schreibt dann eine Warnung ins
Protokoll.

Vor einem Testerlauf ist darum `InpServerUtcOffsetHours` von Hand zu setzen,
und die Protokollzeile "Zeitfeatures: Versatz Server->UTC" ist zu pruefen.
Ein Lauf, der diese Zeile mit 0 zeigt, waehrend der Broker nicht auf UTC
liegt, hat auf vier von zwanzig Features mit verschobenen Werten gerechnet
und ist als Nachweis nicht verwendbar.

### Zu 0.13: der Vorteil steckt nicht im exportierten Modell

Das ist der wichtigste offene Punkt, und er ist leicht zu uebersehen.

Der positive Befund (`docs/RESULTS.md`, Median-Sharpe +1,45 ueber 24 Folds)
stammt von einer **ueberwachten Messlatte** -- einem Gradient-Boosting-
Klassifikator aus `scripts/11_supervised_baseline.py`. Der EA laedt dagegen
eine **PPO-Policy als ONNX**. Das sind zwei verschiedene Modelle.

PPO erreicht mit demselben Kostenprofil und derselben Mindesthaltedauer
einen Median-Sharpe von +1,02 gegen Buy-and-Hold +1,01, bei 5 von 12 Folds
besser als Buy-and-Hold. Das ist ein Gleichstand, kein Vorteil.

Solange das so ist, gibt es nichts freizugeben: der Export traegt den
Vorteil nicht, und das Modell, das ihn traegt, ist nicht exportierbar
(`export_policy` erwartet eine SB3-Policy). Zwei Wege, keiner gegangen:
den Klassifikator selbst nach ONNX bringen, oder PPO so weit treiben, dass
er die Messlatte erreicht.

Die kostenbewusste Schwelle (scripts/18_cost_aware.py) ist gemessen und
neutral: kein Sharpe-Gewinn (-0,29, also -0,7 SE, foldweise 12 von 24) und
dasselbe Rendite/Maximalverlust, aber bei 81 statt 100 % Zeit im Markt. Auch
sie ist kein Weg zu einer Freigabe.

Das Overlay aus Filter und gelerntem Modell (scripts/17_overlay.py) ist
gemessen und negativ: keine der acht Varianten schlaegt das Modell ohne
Overlay, auch nicht bei Rendite/Maximalverlust. Es ist damit kein Weg zu einer
Freigabe.

Der Long/Flat-Regimefilter (scripts/16_regime_filter.py, docs/RESULTS.md) ist
von diesen Bedingungen getrennt zu bewerten: er hat keine freien Parameter,
handelt 10- bis 100-mal seltener und senkt den Maximalverlust in 19 von 21
Fenster/TF-Kombinationen. Auch er ist nicht freigegeben -- gemessen ist der
Entwicklungsbereich, nicht out of sample -- aber was ihm fehlt, ist eine
unverbrauchte Historie ab dem 2026-12-09, kein besseres Modell.

Stand heute sind 0.2, 0.4, 0.5 und 0.11 nicht erfuellt, 0.8 und 0.9 sind
offen, 0.10 ist erledigt und negativ, und 0.13 ist hinfaellig, weil es kein
freizugebendes Modell gibt. 0.2 ist der Punkt, an dem es entschieden wird: ueber 24
Folds und drei Reward-Varianten mit dem festen Kostenmodell schlaegt PPO
Buy-and-Hold in 3 bis 5 von 24 Faellen, ueber fuenf Timeframes in 0 von 15
Kombinationen; mit dem relativen Kostenmodell und Mindesthaltedauer in 5 von
12. Der Null-Kosten-Lauf zeigt, dass auch ohne jede Transaktionskosten nur
Muenzwurf herauskommt.

**Stufe 1 ist nicht freigegeben.** Der Rest dieses Dokuments beschreibt, was
gelten wuerde, wenn sich das aendert. Zahlen in `docs/RESULTS.md`.

## Stufe 1: Demo

**Zweck.** Pruefen, ob der EA technisch tut, was er soll -- nicht, ob die
Strategie Geld verdient. Dafuer ist die Demo zu kurz.

**Dauer.** Bis zur ersten der beiden Bedingungen: mindestens 20 Signale ODER
vier Wochen. 20 Signale sind dabei das Minimum, nicht das Ziel; bei H1 und
einem Agenten mit wenigen Trades koennen vier Wochen zu wenige Signale
liefern. Dann laeuft die Demo weiter.

**Was 20 Signale aussagen.** Nichts ueber Rentabilitaet. Der Standardfehler
der Sharpe bei 20 Trades liegt bei etwa 0.22 pro Trade-Einheit; ein
gemessener Vorteil von 0.5 ist damit nicht von Null zu unterscheiden. Die
Demo prueft Mechanik, nicht Ertrag.

**Einstellungen.**

| Input | Wert | Grund |
|---|---|---|
| `InpUseRiskPercent` | false | fixes Lot wie im Training |
| `InpLots` | 0.10 | wie `env.position.lots` im Training |
| `InpMaxDrawdownPct` | 10.0 | Demo, aber Logik muss getestet werden |
| `InpMaxSpreadUsd` | 2x `spread.typical_usd` des Profils | darueber wird nicht gehandelt |
| `InpMaxHoldingBars` | wie `resolved.env.max_holding` | sonst andere Haltedauer als trainiert |
| `InpMinLogitGap` | wie beim Export dokumentiert | Totzone gegen Flattern |
| `InpVerbose` | true | jede Entscheidung ins Log |
| `InpMagic` | eigene Nummer, nicht geteilt | Trennung von anderen EAs |

**Taeglich zu pruefen.**

1. Jede Entscheidung im Log plausibel: Aktion, Logit-Abstand, Spread.
2. Kein `uebersprungen`-Grund haeuft sich (zu wenige Bars, Spread zu hoch).
3. Keine Position laenger offen als `InpMaxHoldingBars`.
4. Keine Position ausserhalb von Long/Flat/Short 0.10.
5. Slippage je Trade mitschreiben und gegen `slippage.usd_per_side` des
   Profils halten.

**Woechentlich zu pruefen.**

1. Realisierte Kosten je Trade gegen die angesetzten. Weichen sie um mehr als
   50 Prozent ab, ist das Kostenprofil falsch und der Walk-Forward muss mit
   korrigierten Werten wiederholt werden.
2. Spread-Verteilung aufzeichnen. Liegt der Median deutlich ueber
   `typical_usd`, gilt dasselbe.
3. Verteilung der Aktionen gegen die im Backtest. Handelt der EA deutlich
   haeufiger oder seltener, stimmt die Beobachtung nicht -- Paritaet erneut
   pruefen.

**Abbruch der Demo.**

* Eine Abweichung in der Beobachtung gegenueber Python ueber 1e-4.
* Mehr als drei technische Fehler im Log (Modell nicht geladen, CopyRates
  fehlgeschlagen, Order abgelehnt).
* Aktionsverteilung weicht deutlich vom Backtest ab.
* Realisierte Kosten mehr als 50 Prozent ueber den angesetzten.

Bei Abbruch nicht nachjustieren und weiterlaufen lassen. Ursache finden,
Walk-Forward wiederholen, Stufe 0 erneut durchgehen.

## Stufe 2: Live mit reduzierter Groesse

**Voraussetzung.** Stufe 1 ohne Abbruch beendet, und:

* mindestens 20 Signale gesehen,
* Beobachtungsparitaet im Livebetrieb bestaetigt,
* realisierte Kosten innerhalb von 50 Prozent der angesetzten,
* Stufe 0 erneut durchgegangen, diesmal mit den gemessenen Kosten.

**Groesse.** 10 bis 25 Prozent der geplanten. Bei 0.10 Lot geplant heisst das
0.01 bis 0.025 Lot -- `min_lot` des Profils ist 0.01, also praktisch 0.01.
Ist `min_lot` groesser als 25 Prozent der geplanten Groesse, ist eine
reduzierte Live-Stufe nicht moeglich; dann bleibt die Demo laenger laufen.

**Harte Limits.**

| Limit | Wert | Wirkung |
|---|---|---|
| `InpMaxDrawdownPct` | 5.0 | EA stoppt und schliesst, `InpCloseOnDdStop=true` |
| Taegliches Verlustlimit | 2 Prozent des Kontos | manuell, EA deckt es nicht ab |
| Maximale Zahl offener Positionen | 1 | ergibt sich aus Long/Flat/Short |
| Woechentliche Kontrolle | Pflicht | sonst abschalten |

Das taegliche Verlustlimit deckt der EA nicht ab: er kennt nur den Drawdown
gegen das Equity-Hoch. Wer es braucht, prueft es manuell oder ergaenzt es.
Das hier nicht zu verschweigen ist wichtiger, als es zu behaupten.

**Abschalten, wenn.**

* Drawdown-Stopp greift.
* Der Agent liegt nach 50 Trades hinter Buy-and-Hold im gleichen Zeitraum.
* Mehr als zwei Wochen ohne Signal, obwohl der Backtest Signale erwarten
  liesse.
* Der Broker aendert Spread, Kommission oder Swap-Modell.

## Stufe 3: Vergroesserung

Nicht vor 100 Live-Trades. Bei 100 Trades liegt der Standardfehler der Sharpe
pro Trade noch bei etwa 0.10; ein gemessener Vorteil unter 0.2 ist damit
nicht belegt. Vergroesserung in Schritten von maximal einer Verdoppelung, und
nach jedem Schritt vier Wochen beobachten.

## Was dieses Runbook nicht leistet

* Es macht keine Strategie aus einem Modell, das Buy-and-Hold nicht schlaegt.
  Stufe 0.2 ist der Punkt, an dem das entschieden wird.
* Es ersetzt keinen Walk-Forward auf Broker-Daten. Die Trainingsdaten kommen
  von Binance (Spot, echtes Handelsvolumen), gehandelt wird ein CFD mit
  Tick-Volumen. Mindestens `volume_z` verhaelt sich dort anders. Das ist in
  `docs/LEAKAGE_FINDINGS.md` als offenes Risiko gefuehrt und vor Stufe 1 zu
  klaeren.
* Es prueft nicht, ob der Broker den EA erlaubt. FTMO und aehnliche Anbieter
  haben Regeln zu Haltedauer, Wochenenden und Handelsfrequenz, die das
  Environment nicht modelliert.

## Nachtrag: Seed-Ensemble (2026-12-11)

Geprueft, ob ein Ensemble ueber alle Seeds die Seed-Auswahl nach Validierung
schlaegt. Anlass: innerhalb einer Konfiguration korreliert die
Validierungs-Sharpe mit der Test-Sharpe nur mit r = +0,255 (6,5 % erklaerte
Varianz, 294 Paare), die Auswahl eines Gewinners ist also weitgehend eine
Lotterie. Ein Ensemble braucht keine Rangordnung.

Ergebnis: **vorregistriertes Kriterium nicht erfuellt.** Der Median stieg von
-0,40 auf +0,71, aber die Streuung fiel nicht (Faktor 1,003 statt der
vorhergesagten 0,73 bis 0,89), der Zuwachs ist nicht signifikant
(Vorzeichentest 8/12, p = 0,194) und er kommt ueberwiegend aus staerkerer
Marktkopplung: r mit Buy-and-Hold +0,742 gegen +0,104 beim ausgewaehlten Seed,
bei einem B&H-Median von +0,27 auf diesen Foldern. Gegen Buy-and-Hold bleibt
es bei 6 von 12 gegen 5 von 12.

Fuer die Freigabe aendert das nichts. Bedingung 0.4 bleibt unerfuellt, jetzt
bei 70 Varianten.
