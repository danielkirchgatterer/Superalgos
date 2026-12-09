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

## Kosten-Sensitivität, gemessen

`scripts/08_spread_sensitivity.py` misst die vom Walk-Forward gewählten
Modelle auf denselben Testfenstern erneut, nur mit anderen Kosten. Nicht neu
trainiert — dieselben Modelle, dieselben Fenster, 24 Folds.

| Variante | Faktor | Agent Sharpe | B&H Sharpe | Agent Rend. | > B&H | positiv |
|---|---|---|---|---|---|---|
| pnl | **0×** | −0,00 | +1,02 | −0,15 % | 12/24 | 11/24 |
| pnl | 1× | −2,17 | +1,00 | −7,13 % | 3/24 | 3/24 |
| pnl | 2× | −3,96 | +0,98 | −15,75 % | 2/24 | 2/24 |
| pnl | 3× | −5,90 | +0,96 | −24,20 % | 2/24 | 2/24 |
| diff_sharpe | **0×** | +0,16 | +1,02 | +0,10 % | 11/24 | 12/24 |
| diff_sharpe | 1× | −1,19 | +1,00 | −4,39 % | 3/24 | 7/24 |
| diff_sharpe | 2× | −2,54 | +0,98 | −10,00 % | 1/24 | 3/24 |
| diff_sharpe | 3× | −4,02 | +0,96 | −13,97 % | 1/24 | 1/24 |
| penalized | **0×** | +0,61 | +1,02 | +1,58 % | 11/24 | 17/24 |
| penalized | 1× | −1,50 | +1,00 | −5,38 % | 5/24 | 4/24 |
| penalized | 2× | −3,50 | +0,98 | −11,64 % | 2/24 | 2/24 |
| penalized | 3× | −5,60 | +0,96 | −16,54 % | 0/24 | 1/24 |

Faktor 0 setzt Spread, Slippage und Kommission auf null; der Swap bleibt
stehen, weil er an der Haltedauer hängt und nicht am Handel. Die gemessenen
Null-Kosten-Renditen (−0,15 %, +0,10 %, +1,58 %) stimmen auf zwei
Nachkommastellen mit den oben aus Netto plus Kosten gerechneten
Brutto-Werten überein.

### Der Null-Kosten-Lauf sagt mehr als die Kostenfrage

Ohne jede Transaktionskosten schlägt der Agent Buy-and-Hold in **11 bis 12
von 24 Folds** — also genau Münzwurf. Positiv ist er in 11 bis 17 von 24.

Das verschiebt die Diagnose. "Das Signal ist kleiner als die Kosten" wäre
noch Hoffnung: dann müsste man nur die Kosten senken oder seltener handeln.
Die Messung sagt etwas Härteres: **auch ohne Kosten erkennt das Modell keine
Richtung, die Buy-and-Hold überlegen wäre.** Die Kosten machen das Ergebnis
nur deutlich sichtbar, sie verursachen es nicht.

Für die Konsequenzen heißt das: seltener handeln (Punkt 2 unten) senkt den
Verlust, erzeugt aber keinen Vorteil. Der Hebel liegt bei den Merkmalen.

## Timeframe-Vergleich

Fünf Timeframes, drei Reward-Varianten, einheitlich 6 Folds, 1 Seed, 60.000
Schritte je Fold — auch für H1, sonst wäre es kein Vergleich. Die Fenster
lösen sich aus dem Timeframe auf: Training 18 Monate, Validierung und Test
je 90 Tage, bei M15 sind das 8.640 Bars, bei D1 90.

| TF | Reward | Agent Sharpe | Streuung | B&H Sharpe | Agent Rend. | B&H Rend. | > B&H |
|---|---|---|---|---|---|---|---|
| D1 | diff_sharpe | **−0,02** | 3,05 | +1,37 | −0,30 % | +2,84 % | 2/6 |
| D1 | pnl | −0,48 | 3,09 | +1,37 | −1,97 % | +2,84 % | 0/6 |
| D1 | penalized | −0,63 | 2,72 | +1,37 | −1,78 % | +2,84 % | 0/6 |
| H4 | pnl | −2,69 | 2,72 | +0,98 | −2,71 % | +1,10 % | 0/6 |
| H4 | penalized | −3,06 | 2,72 | +0,98 | −3,56 % | +1,10 % | 0/6 |
| H4 | diff_sharpe | −4,59 | 3,69 | +0,98 | −4,20 % | +1,10 % | 0/6 |
| H1 | diff_sharpe | −1,99 | 4,07 | +1,29 | −2,46 % | +1,90 % | 0/6 |
| H1 | pnl | −6,62 | 6,89 | +1,29 | −7,03 % | +1,90 % | 0/6 |
| H1 | penalized | −7,78 | 6,93 | +1,29 | −7,99 % | +1,90 % | 0/6 |
| M30 | diff_sharpe | −3,69 | 7,06 | +0,93 | −5,20 % | +1,29 % | 0/6 |
| M30 | penalized | −13,93 | 6,24 | +0,93 | −13,40 % | +1,29 % | 0/6 |
| M30 | pnl | −13,47 | 5,88 | +0,93 | −14,66 % | +1,29 % | 0/6 |
| M15 | diff_sharpe | −5,82 | 3,67 | +1,17 | −10,22 % | +1,58 % | 0/6 |
| M15 | penalized | −26,80 | 13,64 | +1,17 | −32,22 % | +1,58 % | 0/6 |
| M15 | pnl | −38,68 | 12,05 | +1,17 | −33,07 % | +1,58 % | 0/6 |

**Keine der 15 Kombinationen schlägt Buy-and-Hold in der Mehrheit der
Folds.** Buy-and-Hold ist auf jedem Timeframe positiv (+0,93 bis +1,37).

### Der Befund bestätigt die Kostendiagnose

Der Verlust wächst monoton mit der Handelsfrequenz:

| TF | bester Agent-Sharpe |
|---|---|
| D1 | −0,02 |
| H4 | −2,69 |
| H1 | −1,99 |
| M30 | −3,69 |
| M15 | −5,82 |

M15 verliert rund 300-mal so viel Sharpe wie D1. Der Spread von 24,90 USD je
BTC ist auf jedem Timeframe derselbe, aber auf M15 verteilt er sich auf
kleinere Bewegungen. Das ist dieselbe Ursache wie oben, nur über eine ganze
Dimension sichtbar.

D1 ist mit −0,02 praktisch bei Null — **nicht** weil dort ein Vorteil
auftaucht, sondern weil dort kaum gehandelt wird und die Kosten entsprechend
klein bleiben. Auch D1 schlägt Buy-and-Hold nur in 2 von 6 Folds.

### Ein Nebenbefund zur Timeframe-Abstraktion

Der Standardfehler der annualisierten Sharpe liegt bei **allen fünf
Timeframes bei ±2,01**. Das ist kein Zufall: weil die Fenster in
Kalenderzeit definiert sind (90 Tage Test), enthält jedes Testfenster
dieselbe Menge Information, unabhängig davon, in wie viele Bars sie
zerlegt ist. Mehr Bars auf M15 bedeuten keine höhere Aussagekraft.

Daran gemessen liegen D1 (−0,02) und H1/diff_sharpe (−1,99) innerhalb eines
Standardfehlers um Null — dort ist nichts gemessen, auch nichts Negatives.
M15 und M30 liegen mit −5,82 bis −38,68 weit außerhalb: der Verlust dort ist
real.

### Einschränkung dieses Vergleichs

Das Budget war einheitlich 60.000 Schritte und 1 Seed — ein Vierzigstel des
H1-Vollaufs (150.000 Schritte, 2 Seeds, 24 Folds). Bei M15 deckt das
weniger vom Trainingsfenster ab als bei D1, weil die Fenster dort in Bars
viel größer sind. Gleiche Schritte sind nicht gleiche Datenabdeckung. Für
die Frage, die hier beantwortet wird — schlägt irgendein Timeframe
Buy-and-Hold —, reicht das; für eine Feinentscheidung zwischen D1 und H4
nicht.

Diese Berichte tragen das Budget nicht im JSON, weil das Feld erst danach
eingeführt wurde. `scripts/09_multi_tf.py` weist das aus, statt gleiche
Läufe für ungleiche zu halten.

## Overfitting-Bilanz

| | |
|---|---|
| Läufe insgesamt | 72 (H1 voll) + 90 (TF-Vergleich) |
| Geprüfte TF-×-Reward-Kombinationen | **15** |
| Beste Sharpe über alles (annualisiert) | −0,02 (D1/diff_sharpe) |
| Erwartete Maximal-Sharpe bei 15 nutzlosen Varianten | **+3,56** |
| **Deflationierte Sharpe-Ratio** | **0,000** |

Bei 15 geprüften Kombinationen und einem Standardfehler von ±2,01 müsste das
beste Ergebnis über +3,56 liegen, um nicht durch die Zahl der Versuche
erklärbar zu sein. Gemessen ist −0,02.

Die Zahl steigt mit jeder weiteren Variante: bei 3 Varianten läge die Latte
bei +1,71, bei 18 bei +3,73. Wer lange genug sucht, findet einen Gewinner —
das ist der Grund für diese Rechnung und nicht ihr Nebenprodukt.

Hier ist das allerdings nebensächlich: ein negatives Ergebnis braucht keine
Mehrfachtest-Korrektur, um als nicht belegt zu gelten.

Zwei Mängel in der Buchführung sind behoben: `09_multi_tf.py` schrieb seine
Läufe nicht ins Experiment-Log, weshalb der Zähler nur die drei
H1-Varianten sah und die Latte zu niedrig ansetzte; und das Budget wurde
aus `best_timesteps` gelesen — dem Zeitpunkt des besten Modells — statt aus
dem Rechenbudget, was gleiche Läufe als ungleich auswies.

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
  D1 ist gerechnet: keine der 15 Kombinationen schlägt Buy-and-Hold in der
  Mehrheit der Folds. Auf D1 verliert der Agent am wenigsten, weil er dort
  am seltensten handelt — nicht, weil dort ein Vorteil auftaucht.

## Was sich lohnen würde

Nach dieser Diagnose — Signal kleiner als Kosten — in dieser Reihenfolge:

1. **Längerer Timeframe.** Gerechnet, siehe oben: D1 verliert am wenigsten,
   schlägt Buy-and-Hold aber auch nur in 2 von 6 Folds. Es verschiebt die
   Verlusthöhe, nicht das Vorzeichen.
2. **Handelsfrequenz hart begrenzen.** Nicht über die Reward-Strafe, sondern
   über eine Mindesthaltedauer im Environment. 145 Trades je 90 Tage sind
   bei diesem Spread nicht tragbar. Das senkt den Verlust, erzeugt aber
   keinen Vorteil — siehe der Null-Kosten-Lauf.
3. **Positionsgröße nach Signalstärke.** Der Logit-Abstand ist vorhanden,
   wird aber nur als Totzone genutzt. Große Positionen bei hoher
   Überzeugung, kleine bei geringer, ändern das Kosten-Nutzen-Verhältnis.
4. **Andere Merkmale.** Die aktuellen zehn sind Standardindikatoren auf
   Preis und Volumen. Was sie erkennen, erkennen alle. Nach dem
   Null-Kosten-Lauf ist das der eigentliche Hebel und nicht die Nummer vier
   auf der Liste: ohne Merkmale, die mehr sehen, ändern die Punkte 1 bis 3
   nur die Verlusthöhe.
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
