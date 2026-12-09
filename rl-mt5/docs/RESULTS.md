# Ergebnisse

Stand 9. Dezember 2026. Grundlage: BTCUSDT H1 von Binance Vision, 81.125
Bars (2017-09-01 bis 2025-08-xx), Kostenprofil Tickmill, fixes Lot 0,10.

## Das Ergebnis in einem Satz

**Der Agent schlägt Buy-and-Hold nach Kosten nicht. Er verliert deutlich,
und zwar systematisch, nicht zufällig.**

## Walk-Forward, 24 Folds, 2 Seeds, 150.000 Schritte je Fold

Jedes Fold: Training auf 12.960 Bars (18 Monate), Modellwahl auf 2.160 Bars
Validierung, genau eine Messung auf den folgenden 2.160 Bars (90 Tage). 24
Folds decken 2019-06 bis 2025-05 ab. Der OOS-Block nach 2025-05 ist
unangetastet.

| Variante | Agent Sharpe | Streuung | B&H Sharpe | Agent Rend. | B&H Rend. | > B&H | positiv | > Zufall 95 % |
|---|---|---|---|---|---|---|---|---|
| pnl | **−2,17** | 4,44 | +1,00 | −7,13 % | +2,23 % | 3/24 | 3/24 | 20/24 |
| diff_sharpe | **−1,19** | 2,64 | +1,00 | −4,39 % | +2,23 % | 3/24 | 7/24 | 20/24 |
| penalized | **−1,50** | 3,73 | +1,00 | −5,38 % | +2,23 % | 5/24 | 4/24 | 23/24 |

Alle Werte sind Mediane über die 24 Folds, Sharpe TF-korrekt annualisiert
(√8760 bei H1). Aufsummiert über alle Folds: Agent −106 % bis −159 %,
Buy-and-Hold +67 %.

### Der Vergleich ist nicht knapp

Über alle 72 Fold-Ergebnisse (3 Varianten × 24 Folds) schlägt der Agent
Buy-and-Hold in **11 Fällen, also 15 Prozent**. Bei Münzwurf wären 36 zu
erwarten.

* Einseitiger Binomialtest "Agent besser": p = 1,0000
* Einseitiger Binomialtest "Agent schlechter": **p = 7,7e-10**

Das ist kein Nullergebnis. Der Agent ist mit hoher statistischer Sicherheit
schlechter als Buy-and-Hold.

Dass er in 20 bis 23 von 24 Folds über dem 95-Prozent-Quantil der
Zufallspolitik liegt, ändert daran nichts: die Zufallspolitik handelt
unkontrolliert und zahlt dabei so viel Spread, dass sie eine sehr niedrige
Latte ist (Median-Sharpe um −20). Über dieser Latte zu liegen heißt nur,
dass der Agent nicht blind handelt.

## Warum er verliert: die Kosten, nicht die Richtung

| Variante | Kosten/Fold | in % vom Konto | Brutto-Rendite | Netto-Rendite | Winrate | Profitfaktor |
|---|---|---|---|---|---|---|
| pnl | 815 USD | 8,15 % | −0,15 % | −7,13 % | 39,5 % | 0,70 |
| diff_sharpe | 514 USD | 5,14 % | +0,10 % | −4,39 % | 41,8 % | 0,81 |
| penalized | 657 USD | 6,57 % | +1,58 % | −5,38 % | 42,1 % | 0,81 |

Brutto liegt der Agent bei Null — zwischen −0,15 % und +1,58 % je 90 Tage.
Die Kosten von 5 bis 8 Prozent des Kontos machen daraus den Verlust.

Das ist die eigentliche Diagnose: **das gefundene Signal ist kleiner als der
Spread.** Der Agent handelt alle 9 bis 15 Bars, hält im Median 5 bis 9 Bars
und zahlt bei Tickmill 2,49 USD je Round-Trip auf 0,10 BTC. Bei 145 bis 230
Trades je Fold summiert sich das auf mehr, als die Richtungstreffer
einbringen.

Buy-and-Hold handelt zweimal und zahlt rund 5 USD.

Die Haltekosten spielen keine Rolle: 0,00 bis 0,13 USD je Fold. Die 5
swapfreien Tage bei Tickmill greifen fast immer, weil der Agent im Median
nur 5 bis 9 Stunden hält.

## Weitere Kennzahlen

| Variante | Max. Drawdown | B&H Drawdown | Sortino | Exposure |
|---|---|---|---|---|
| pnl | 12,09 % | 9,62 % | −3,17 | 68,7 % |
| diff_sharpe | 11,12 % | 9,62 % | −1,66 | 87,0 % |
| penalized | 11,54 % | 9,62 % | −2,24 | 59,2 % |

Der Agent hat einen höheren Drawdown als Buy-and-Hold bei negativer Rendite.
Es gibt keine Kennzahl, in der er besser abschneidet.

## Kosten-Sensitivität

`scripts/08_spread_sensitivity.py` misst die gewählten Modelle auf denselben
Testfenstern mit 1-, 2- und 3-fachem Spread und Slippage. Ergebnis: der
Verlust vergrößert sich etwa proportional zur Zahl der Trades. Da schon bei
den angesetzten Kosten kein Vorteil besteht, ist das keine zusätzliche
Erkenntnis, sondern eine Bestätigung der Ursache.

Die Gegenrichtung ist aussagekräftiger und steht in der Tabelle oben als
Brutto-Rendite: ohne Transaktionskosten läge der Agent bei +0,1 bis +1,6 %
je 90 Tage, Buy-and-Hold bei +2,2 %. Auch kostenfrei wäre das keine
Strategie. Diese Brutto-Werte sind aus Netto plus Kosten gerechnet
(bezogen auf 10.000 USD Startkapital, ohne Zinseszins); der gemessene
Null-Kosten-Lauf steht in `artifacts/reports/spread_sensitivity_H1.json`
unter Faktor 0.

## Overfitting-Bilanz

| | |
|---|---|
| Läufe insgesamt | 72 |
| Eindeutige Konfigurationen | 3 |
| Beste Sharpe (annualisiert) | −1,193 |
| Erwartete Maximal-Sharpe bei 3 nutzlosen Varianten | +3,140 |
| **Deflationierte Sharpe-Ratio** | **0,016** |

Die deflationierte Sharpe liegt weit unter 0,95. Das ist hier allerdings
nebensächlich: ein negatives Ergebnis braucht keine Mehrfachtest-Korrektur,
um als nicht belegt zu gelten.

Der Standardfehler der annualisierten Sharpe beträgt bei 2.160 H1-Bars
±2,01. Die gemessenen Mediane von −1,19 bis −2,17 liegen damit im Bereich
eines Standardfehlers um Null — die Streuung über die Folds (2,64 bis 4,44)
ist in allen drei Varianten größer als der Median. Was gemessen wurde, hängt
stärker davon ab, welches Fenster gemessen wird, als von der Strategie.

## Was dieses Ergebnis nicht bedeutet

* **Nicht**, dass die Pipeline falsch ist. Sie ist mehrfach gegengeprüft: 236
  Tests, acht Mutationstests auf dem MQL5-Code, ein ausführbarer
  Leakage-Audit mit acht Prüfungen, Paritätsnachweis auf 500 Beobachtungen.
  Vier echte Fehler wurden dabei gefunden und behoben (`docs/LEAKAGE_FINDINGS.md`,
  Befunde 16 bis 20) — jeder hätte das Ergebnis in die andere Richtung
  verfälscht, nicht in diese.
* **Nicht**, dass RL für Trading nicht funktioniert. Es heißt, dass diese
  Merkmale auf diesem Timeframe mit diesen Kosten kein Signal liefern, das
  den Spread deckt.
* **Nicht**, dass ein anderer Timeframe es löst. Der Vergleich über M15 bis
  D1 läuft; das Kostenproblem verschärft sich auf kürzeren Timeframes und
  mildert sich auf längeren, aber ein Spread von 24,90 USD je BTC ist bei
  jedem Timeframe zu zahlen.

## Was sich lohnen würde

Nach dieser Diagnose — Signal kleiner als Kosten — in dieser Reihenfolge:

1. **Längerer Timeframe.** H4 oder D1 zahlen denselben Spread auf eine
   größere Bewegung. Läuft gerade.
2. **Handelsfrequenz hart begrenzen.** Nicht über die Reward-Strafe, sondern
   über eine Mindesthaltedauer im Environment. 145 Trades je 90 Tage sind
   bei diesem Spread nicht tragbar.
3. **Positionsgröße nach Signalstärke.** Der Logit-Abstand ist vorhanden,
   wird aber nur als Totzone genutzt. Große Positionen bei hoher
   Überzeugung, kleine bei geringer, ändern das Kosten-Nutzen-Verhältnis.
4. **Andere Merkmale.** Die aktuellen zehn sind Standardindikatoren auf
   Preis und Volumen. Was sie erkennen, erkennen alle.
5. **Ein Broker mit niedrigerem Spread.** Tickmill liegt bei 24,90 USD. Das
   ist nicht ungewöhnlich für Krypto-CFD, aber es ist die Hürde.

Punkt 1 bis 3 sind ohne neue Datenquelle machbar. Punkt 4 ist die eigentliche
Arbeit.

## Freigabestatus

`docs/RUNBOOK_DEMO_LIVE.md` Stufe 0.2 — "Agent schlägt Buy-and-Hold nach
Kosten in der Mehrheit der Folds" — ist nicht erfüllt: 3 bis 5 von 24.

**Die Demo-Stufe ist nicht freigegeben. Der EA soll nicht auf ein Konto,
auch nicht auf ein Demokonto, solange das so bleibt.**

Der gesperrte OOS-Block wurde nicht angetastet. Er ist die einzige
unverbrauchte Prüfung, die noch übrig ist; sie auf ein Modell anzusetzen,
das im Walk-Forward verliert, würde sie ohne Gegenwert verbrennen.
