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

## Woran es liegt: Information ist da, sie deckt den Spread nicht

Nach dem Null-Kosten-Lauf blieb eine offene Frage. Wenn der Agent auch ohne
Kosten nur Münzwurf gegen Buy-and-Hold spielt, liegt es dann daran, dass in
den Features keine Information steckt — oder daran, dass PPO sie nicht
findet? Die Frage ist wichtig, weil die Antworten in entgegengesetzte
Richtungen zeigen: im ersten Fall ist mehr Training sinnlos, im zweiten
nicht.

`scripts/10_signal_check.py` trennt sie. Statt PPO zu trainieren wird je
Walk-Forward-Fenster ein Klassifikator auf das Vorzeichen des Returns über
`h` Bars gefittet — Scaler strikt train-only, Trainingsfenster um `h` Bars
gekürzt, damit das Ziel nicht ins Training ragt — und genau einmal auf dem
Testfenster gemessen. Kennzahl ist die ROC-AUC. 0,500 heißt kein Signal.

### Das Signal ist echt

Auf H1 über 8 Folds, Ziel Open(i+1) → Open(i+2):

| Merkmalssatz | Modell | AUC Median | Folds > 0,50 |
|---|---|---|---|
| v1 (10 Standard) | logreg | 0,5565 | 8/8 |
| v1 (10 Standard) | boosting | 0,5620 | 8/8 |
| v1+v2 (20) | logreg | 0,5597 | 8/8 |
| **v1+v2 (20)** | **boosting** | **0,5632** | **8/8** |

Ein Permutationstest sichert das ab. Wird das Ziel innerhalb des Fensters
gemischt, die Features bleiben wie sie sind, fällt die AUC über 10 Folds auf
0,5041 (Streuung 0,0200). Echt gemessen: 0,5611 (Streuung 0,0231). Die
Differenz von +0,0569 sind **5,9 Standardfehler, in 10 von 10 Folds**.

In den Features steckt also Information. Mehr Training war nicht deshalb
sinnlos, weil nichts da ist.

### Ein Nebenbefund zur Zieldefinition

Dieselbe Messung auf drei Ziele:

| Ziel | AUC Median |
|---|---|
| Close(i) → Close(i+1) | 0,5631 |
| Open(i+1) → Open(i+2) | 0,5691 |
| **Close(i) → Open(i+1)** (nur die Eröffnungslücke) | **0,4953** |

Die Eröffnungslücke trägt kein Signal. Das ist der Teil der Bewegung, der
zwischen Entscheidung und Fill liegt und deshalb nicht handelbar ist. Wer
Close-zu-Close misst, mischt handelbares und nicht handelbares zusammen;
`tradeable_target` in `rlmt5/supervised.py` zielt deshalb auf Open-zu-Open.
Dass hier gerade kein Signal liegt, ist beruhigend: wäre die Lücke
vorhersagbar, wäre das ein Leakage-Verdacht.

### Die Kostenhürde, gerechnet — und ein Fehler darin

Ein Trade gewinnt oder verliert im Mittel `m` (mittlere absolute Bewegung
über den Horizont) und kostet `k` je Round-Trip. Der Erwartungswert ist
`m·(2p−1) − k`, also null bei

```
p* = 0,5 + k / (2·m)
```

Die erste Fassung dieser Rechnung hier war falsch. Sie setzte `k` mit 0,074 %
an — ein Wert, der zu keinem Kurs der Datenreihe passt. Nachgerechnet mit
`scripts/12_breakeven.py`, das die Kosten je Bar aus dem Kostenmodell holt
statt aus einem Durchschnittskurs:

| TF | Horizont | `m` | `p*` (fester USD-Spread) | `p*` (relativer Spread) |
|---|---|---|---|---|
| H1 | 1 Bar | 0,44 % | **75,7 %** | 54,4 % |
| H1 | 6 Bars | 1,08 % | 60,4 % | 51,8 % |
| H1 | 24 Bars | 2,32 % | 54,8 % | 50,8 % |
| H1 | 48 Bars | 3,34 % | 53,4 % | 50,6 % |
| H1 | 96 Bars | 4,88 % | 52,3 % | 50,4 % |
| H4 | 1 Bar | 0,88 % | 62,8 % | 52,2 % |
| H4 | 24 Bars | 4,88 % | 52,3 % | 50,4 % |
| D1 | 1 Bar | 2,31 % | 54,9 % | 50,8 % |
| D1 | 24 Bars | 13,45 % | 50,8 % | 50,1 % |

Die beiden rechten Spalten unterscheiden sich um ein Vielfaches, und der
Grund ist ein Mangel im Kostenmodell, nicht in den Daten.

### Der feste USD-Spread ist über diese Datenreihe nicht gültig

Tickmill quotiert den Spread als festen Betrag: 24,90 USD. Angewandt auf
eine Reihe, in der der Kurs von 4.000 auf 120.000 USD steigt, bedeutet
derselbe Betrag einmal 0,62 % und einmal 0,02 % des Nominals. Über die
Walk-Forward-Folds gemessen:

| Fold | Testfenster | Median-Kurs | Round-Trip-Kosten | `p*` bei h=24 |
|---|---|---|---|---|
| 2 | 2019-12 … 2020-03 | 8.571 | **0,4203 %** | 60,8 % |
| 4 | 2020-06 … 2020-08 | 9.623 | 0,3452 % | 62,4 % |
| 7 | 2021-02 … 2021-05 | 55.570 | 0,0669 % | 51,0 % |
| 19 | 2024-02 … 2024-05 | 64.252 | 0,0555 % | 51,2 % |
| 22 | 2024-11 … 2025-02 | 97.458 | **0,0359 %** | 50,9 % |

Faktor 12 zwischen dem teuersten und dem billigsten Fold, allein aus dem
Kurs. Kein Broker lässt den Spread bei 25 USD stehen, wenn sich der Kurs
verzehnfacht. Das feste Modell belastet die frühen Folds also systematisch
zu stark — und die bisherigen Messungen liefen auf genau diesen Folds.

`config/costs/tickmill_relativ.yaml` rechnet Spread und Slippage als Anteil
des Kurses, abgeleitet aus dem offiziellen USD-Betrag und dem Kurs, zu dem
er quotiert ist. **Am heutigen Kurs sind beide Profile identisch** — ein
Test in `tests/test_costs.py` hält das fest. Der Wechsel senkt die Kosten
für den Livebetrieb also um nichts; er korrigiert nur die Rückrechnung auf
die Jahre mit niedrigem Kurs. Was er voraussetzt, ist der Referenzkurs der
Quotierung, und der ist nicht dokumentiert: er steht als `[assumption]` im
Profil und ist dessen empfindlichster Parameter.

Ein zweiter Posten verdient dieselbe Skepsis. Von den 34,90 USD Round-Trip
sind 10,00 USD Slippage, und die hat keine Quelle — 29 % der Kosten sind
eine Annahme. Sie ist im Profil als solche markiert.

### Die überwachte Messlatte

`scripts/11_supervised_baseline.py` schließt die Lücke: derselbe
Klassifikator läuft als Policy durch dasselbe `TradingEnv`, mit denselben
Kosten, Fills und Kennzahlen. Er sieht nur die letzte Bar des Fensters und
kennt keine Position, keinen Drawdown und keine Haltedauer — es ist keine
Strategie, sondern eine Diagnose. Ist auch er negativ, reicht die
Information nicht für den Spread, und kein Lernverfahren ändert das. Ist er
positiv und PPO nicht, schöpft PPO nicht aus, was da ist.

Erste Messung, H1, Horizont 1 Bar, 4 Folds, Satz v1, boosting:

| Schwelle | Sharpe | Rendite | Trades | Kosten | > B&H |
|---|---|---|---|---|---|
| 0,00 | −21,68 | −26,06 % | 831 | 2.957 USD | 0/4 |
| 0,10 | −12,38 | −5,93 % | 238 | 851 USD | 0/4 |

Train-AUC 0,634, also hat das Modell im Training etwas gelernt. Netto ist es
tief negativ, und die Richtung der Schwelle ist aussagekräftig: weniger
Trades heißt weniger Verlust. Das ist dieselbe Kostendiagnose, nur ohne RL —
und es bestätigt die Hürdentabelle an der Stelle, an der sie das Scheitern
vorhersagt.

### Die Dosis-Wirkung: es sind die Kosten, und sie sind steuerbar

Wenn die Kostenhürde die Erklärung ist, dann muss sich das Ergebnis
verbessern, sobald weniger gehandelt wird — und zwar in einer geordneten
Reihe, nicht an einem Punkt. Das ist eine Vorhersage mit Richtung, also
prüfbar. Gemessen mit `scripts/11_supervised_baseline.py`, festes
Kostenmodell, 12 Folds, Merkmalssatz v1+v2, boosting, Schwelle 0:

| Horizont | Mindesthaltedauer | mittl. Haltedauer | Trades | Kosten | Sharpe |
|---|---|---|---|---|---|
| 1 Bar (H1, nur v1, 4 Folds) | keine | — | 208 | 739 USD | **−21,68** |
| 1 Bar (H4) | 1 Bar | 2,3 | 212 | 749 USD | −2,32 |
| 6 Bars (H1) | 6 Bars | 10,8 | 188 | 663 USD | −1,36 |
| 24 Bars (H1) | 24 Bars | 30,5 | 66 | 231 USD | −0,83 |
| 48 Bars (H1) | 48 Bars | 55,6 | 36 | 126 USD | **+0,02** |
| 96 Bars (H1) | 96 Bars | 100,5 | 20 | 70 USD | −0,29 |

Die Reihe steigt monoton über fast drei Größenordnungen im Sharpe, kreuzt die
Null bei 48 Bars Haltedauer — und kippt bei 96 wieder. Buy-and-Hold liegt auf
diesen Folds bei +0,21.

Das ist die Bestätigung der Kostendiagnose, und es ist eine stärkere Form von
Beleg als ein einzelner guter Wert: eine vorhergesagte Richtung, die über
eine geordnete Parameterreihe hält. Die erste Zeile ist nicht streng
vergleichbar — sie wurde auf 4 Folds und nur mit dem ersten Merkmalssatz
gemessen — die übrigen fünf sind es.

Der Knick bei 96 Bars ist genauso aufschlussreich wie der Anstieg davor. Die
Kosten sinken weiter (70 statt 126 USD), das Ergebnis aber nicht: bei 20
Trades je Testfenster ist die Kostenbremse ausgereizt, und was bleibt, ist
ein Signal, das über 96 Bars schwächer ist als über 24. Beide Effekte laufen
gegeneinander, und ihr Optimum liegt bei dieser Kostenstruktur dort, wo der
Sharpe gerade die Null berührt — nicht darüber.

**Was es nicht ist: ein Ergebnis.** +0,02 bei einem Standardfehler von ±2,01
je Fold ist von Null nicht zu unterscheiden. Und die Schwellenstaffel auf
demselben Punkt zeigt, wie leicht man sich hier täuscht:

| Schwelle | Trades | Kosten | Sharpe |
|---|---|---|---|
| 0,00 | 66 | 231 USD | −0,83 |
| 0,10 | 62 | 221 USD | −0,34 |
| 0,15 | 44 | 159 USD | **−0,23** |
| 0,20 | 28 | 101 USD | −0,65 |
| 0,25 | 16 | 56 USD | −0,80 |
| 0,30 | 6 | 21 USD | −0,36 |

Hier ist nichts monoton. Der beste Wert liegt in der Mitte, und bei 6 Trades
je Fenster ist ohnehin nur noch Rauschen zu messen. Wer aus dieser Spalte den
Maximalwert nimmt und als Ergebnis ausgibt, meldet die Zahl der Versuche und
nicht die Qualität der Strategie. Die Haltedauer-Reihe darüber trägt, die
Schwellen-Reihe hier trägt nicht.

### Die Ablation: es ist nicht nur die Bremse

Zwei Dinge wurden gleichzeitig verändert — der Vorhersagehorizont und die
Mindesthaltedauer. Ohne Trennung wäre nicht klar, welches wirkt. Also derselbe
Lauf mit kurzem Horizont, aber gleicher Bremse:

| Horizont | Bremse | Train-AUC | Sharpe bei Schwelle 0 / 0,10 / 0,15 |
|---|---|---|---|
| 1 Bar | 24 Bars | 0,651 | −2,90 / −1,79 / −0,54 |
| **24 Bars** | 24 Bars | **0,821** | **−0,83 / −0,34 / −0,23** |

Beide Zeilen handeln gleich oft und zahlen etwa gleich viel. Der Unterschied
liegt am Ziel: wer auf eine Bar voraus trainiert und dann 24 Bars halten muss,
hält etwas, worauf er nicht trainiert hat. Die Zieldefinition muss zur
Haltedauer passen — das ist nicht dasselbe wie weniger handeln, und beide
Hebel wirken getrennt.

### D1 ist mit diesen Daten nicht messbar

Der Timeframe mit der niedrigsten Kostenhürde ist auch der mit den wenigsten
Daten. 9,3 Jahre BTC ergeben 3.385 Tagesbars; ein Trainingsfenster von 18
Monaten sind 540 Zeilen, nach Warmup 158, und ein Testfenster 90. Der
Signaltest fiel mit den Standard-Mindestwerten (500 Trainings-, 200
Testzeilen) deshalb stillschweigend ganz heraus — ein Mangel, der erst
auffiel, als die Tabelle leer blieb. Mit gesenkten Mindestwerten erzwungen:

| Satz | Horizont | Modell | AUC Median | AUC min | AUC max |
|---|---|---|---|---|---|
| v1 | 1 | logreg | 0,5363 | 0,4863 | 0,5843 |
| v1 | 6 | boosting | 0,5825 | 0,2489 | 0,6991 |
| v1 | 24 | logreg | 0,4431 | **0,0000** | **0,8923** |

Die Mediane sehen brauchbar aus, die Spannen entlarven sie: bei 60 bis 90
Testzeilen schwankt die AUC von 0,00 bis 0,91. Das sind keine Messwerte,
sondern Rauschen mit Dezimalstellen. **Für D1 ist die Frage mit diesem
Datenbestand nicht entscheidbar** — nicht negativ, sondern unbeantwortbar.
Wer sie beantworten will, braucht Tagesdaten über mehrere Jahrzehnte, und die
gibt es für BTC nicht.

## Mit korrigiertem Kostenmodell: der erste positive Befund

Dieselbe überwachte Messlatte, derselbe Code, 24 Folds statt 12 — nur mit
`tickmill_relativ` statt dem festen USD-Spread. Horizont 6 Bars,
Mindesthaltedauer 6 Bars, Merkmalssatz v1+v2, boosting, Schwelle 0:

| | Agent | Buy-and-Hold |
|---|---|---|
| Sharpe, Median über 24 Folds | **+1,45** | +0,38 |
| Sharpe, Mittel | +0,71 | — |
| Rendite je Fold (90 Tage), Median | **+3,41 %** | +0,58 % |
| Aufgezinst über alle 24 Folds (≈6 Jahre) | **+116,0 %** | +53,0 % |
| Folds mit positiver Rendite | **18 / 24** | — |
| Folds besser als Buy-and-Hold | 14 / 24 | — |
| Trades je Fold | 214 | 1 |
| Kosten je Fold | 260 USD | — |

Die Testfenster überlappen nicht (Schrittweite = Fensterlänge), also sind die
Fold-Zählungen echte Binomialexperimente:

* **18 von 24 Folds positiv**: unter Münzwurf p = **0,0113**.
* **14 von 24 besser als Buy-and-Hold**: p = 0,27 — **nicht signifikant.**

Beide Sätze stimmen gleichzeitig und widersprechen sich nicht. Der Agent ist
gleichmäßiger, Buy-and-Hold hat einzelne sehr große Folds (+35,4 % in Fold 21,
+26,98 % in Fold 6). Aufgezinst liegt der Agent trotzdem bei mehr als dem
Doppelten, weil er die großen Verlustfolds von Buy-and-Hold nicht mitnimmt:
Fold 7 (−20,95 %), Fold 22 (−17,75 %), Fold 20 (−14,14 %).

Der schlechteste Agentenfold ist Fold 11 mit −22,98 % — dort verliert auch
Buy-and-Hold (−19,44 %). Die Streuung über die Folds beträgt 2,08; der
Standardfehler des Medians ist damit 0,42, und +1,45 liegt 3,5 Standardfehler
über Null.

### Woher der Unterschied zum vorigen Ergebnis kommt

Nicht aus niedrigeren Kosten im Livebetrieb — am heutigen Kurs rechnen beide
Profile identisch, und ein Test hält das fest. Der Unterschied liegt
ausschließlich in der Rückrechnung: dieselbe Strategie zahlte in Fold 2 (BTC
bei 8.571) mit dem festen USD-Spread 0,42 % je Round-Trip und zahlt mit dem
relativen 0,039 %. Bei 214 Trades je Fold ist das der Unterschied zwischen
−1,36 und +1,45.

Damit verschiebt sich auch das Optimum der Haltedauer. Unter hohem Kostendruck
lag es bei 48 Bars, weil nur die Kostenbremse zählte. Mit realistischen Kosten
liegt es bei 6 Bars, weil dort das Signal am stärksten ist und die Kosten es
nicht mehr auffressen. Beides folgt aus derselben Formel.

### Die Horizontreihe unter realistischen Kosten

Alle neun Kombinationen, dieselben 24 Folds:

| Horizont | Bremse | Schwelle | Sharpe | Trades | Kosten | > B&H | positiv |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 0,00 | −1,82 | 794 | 983 USD | 7/24 | 7/24 |
| 1 | 0 | 0,10 | +0,37 | 189 | 132 USD | 10/24 | 13/24 |
| 1 | 0 | 0,15 | +0,10 | 31 | 26 USD | 13/24 | 12/24 |
| **6** | **6** | **0,00** | **+1,45** | 214 | 260 USD | 14/24 | 18/24 |
| **6** | **6** | **0,10** | **+1,23** | 162 | 201 USD | 12/24 | 15/24 |
| 6 | 6 | 0,15 | +0,51 | 90 | 125 USD | 11/24 | 15/24 |
| 24 | 24 | 0,00 | −0,48 | 67 | 81 USD | 9/24 | 10/24 |
| 24 | 24 | 0,10 | +0,23 | 66 | 81 USD | 10/24 | 14/24 |
| 24 | 24 | 0,15 | +0,29 | 50 | 60 USD | 13/24 | 13/24 |
| 48 | 48 | 0,00 | +0,59 | 37 | 45 USD | 12/24 | 13/24 |
| 48 | 48 | 0,10 | −0,11 | 38 | 46 USD | 7/24 | 9/24 |
| 48 | 48 | 0,15 | +0,24 | 32 | 44 USD | 12/24 | 13/24 |

Horizont 6 liegt bei allen drei Schwellen vorn, und das ist mehr wert als der
Spitzenwert allein: der Vorteil hängt nicht an der Schwelle, über die er
gefunden wurde.

Was sich **nicht** sagen lässt, ist dass hier eine saubere Kurve mit einem
Maximum steht. Bei Schwelle 0 lauten die Werte −1,82 / +1,45 / −0,48 / +0,59
für die Horizonte 1 / 6 / 24 / 48. Der Standardfehler des Medians ist 0,42,
also liegen 24 und 48 Bars nur etwa 1,3 Standardfehler auseinander und sind
nicht zu unterscheiden. Belastbar ist zweierlei:

* **Horizont 1 ist klar schlecht.** Bei 794 Trades und 983 USD Kosten je Fold
  ist das die kostendominierte Ecke, und sie liegt 4,3 Standardfehler unter
  Null.
* **Horizont 6 ist klar besser als Null** (3,5 Standardfehler) und der beste
  der vier. Dass er besser ist als 24 und 48, ist dagegen nicht belegt — die
  Differenz zu +0,59 beträgt 1,4 Standardfehler.

Die Kostenformel erklärt die kostendominierte Ecke und die Richtung. Sie
erklärt nicht, warum genau 6 Bars gewinnen; das kann die Auswahl aus vier
Werten sein.

### Die Gegenprobe zum Kostenmodell

Dieselbe Variante, dieselben 24 Folds, nur das Kostenmodell getauscht —
Horizont 24, Bremse 24 Bars:

| Schwelle | fester USD-Spread | relativer Spread | Differenz |
|---|---|---|---|
| 0,00 | −1,12 | −0,48 | +0,64 |
| 0,10 | −0,13 | +0,23 | +0,36 |
| 0,15 | −0,23 | +0,29 | +0,52 |

Die Kosten je Fold fallen dabei von 238 auf 81 USD. Der Effekt ist also
isoliert und reproduzierbar: er kommt allein aus dem Kostenmodell, nicht aus
anderen Folds, anderen Features oder einem anderen Modell.

### Ein Vergleich, der nicht sauber ist

Der Purge-Abstand zwischen den Fenstern ist gleich dem Warmup, und der Warmup
hängt vom Merkmalssatz ab: 128 Bars bei v1, 382 bei v1+v2. Damit verschieben
sich die Foldgrenzen, sobald der Satz wechselt — und mit ihnen der Benchmark.
Gemessen auf denselben 24 Folds nominell, aber tatsächlich auf verschobenen
Fenstern:

| Satz | Purge | Buy-and-Hold Sharpe |
|---|---|---|
| v1 (10) | 128 | +1,01 |
| v1+v2 (20) | 382 | +0,38 |

Agent-Sharpes zwischen den beiden Sätzen sind deshalb **nicht direkt
vergleichbar**. Wer v1 bei +0,10 und v1+v2 bei +1,45 nebeneinanderstellt,
vergleicht auch zwei verschiedene Zeitfenster. Innerhalb eines Satzes sind die
Vergleiche sauber; der Satzwechsel braucht entweder einen festen Purge für
beide oder den Vergleich gegen den jeweils eigenen Benchmark.

### Der Stresstest: der Vorteil hält eine Verdoppelung aus, keine Verdreifachung

Dieselbe Variante, dieselben 24 Folds, nur Spread und Slippage multipliziert:

| Faktor | Round-Trip | Kosten/Fold | Sharpe | B&H | > B&H | positiv |
|---|---|---|---|---|---|---|
| 1× | 0,039 % | 260 USD | **+1,45** | +0,38 | 14/24 | 18/24 |
| 2× | 0,078 % | 520 USD | +0,61 | +0,38 | 13/24 | 14/24 |
| 3× | 0,113 % | 781 USD | −0,03 | +0,37 | 9/24 | 11/24 |
| 5× | 0,194 % | 1.301 USD | −1,47 | +0,36 | 6/24 | 4/24 |

Die Reihe ist fast perfekt linear: aus den Punkten 1× bis 3× wären bei 5×
−1,54 vorhergesagt, gemessen sind −1,47. Über alle vier Punkte R² = 0,9983,
Steigung −0,72 Sharpe je Kostenfaktor, **Nulldurchgang bei Faktor 2,94**.

Das ist mehr als ein Stresstest: es bestätigt das Kostenmodell quantitativ.
Der Sharpe hängt linear an den Kosten, mit der Steigung, die die Formel
erwartet. Praktisch heißt es: solange der tatsächliche Round-Trip unter etwa
0,11 % des Nominals bleibt, trägt der Befund. Gegen die angesetzten 0,039 %
ist das ein knapp dreifacher Puffer — und 10 der 34,90 USD sind eine
unbelegte Slippage-Annahme.

### Die beiden Modellgegenproben

| Variante | Train-AUC | Sharpe | eigener B&H | > B&H | positiv |
|---|---|---|---|---|---|
| v1+v2, boosting | 0,767 | **+1,45** | +0,38 | 14/24 | 18/24 |
| v1+v2, logreg | 0,580 | +0,74 | +0,38 | 13/24 | 14/24 |
| v1 allein, boosting | 0,703 | +0,15 | **+1,01** | 10/24 | 13/24 |

**Die Modellart hält der Befund aus.** Logistische Regression, also ein rein
lineares Modell ohne Wechselwirkungen, findet dieselbe Richtung bei etwa
halber Höhe. Ein Effekt, der nur mit Gradient Boosting auftritt, wäre
verdächtig; dieser nicht.

**Der Merkmalssatz nicht.** v1 allein liegt bei +0,15 gegen seinen eigenen
Benchmark von +1,01 — deutlich schlechter als Buy-and-Hold, in 10 von 24
Folds besser. Da die Benchmarks wegen des unterschiedlichen Purge
auseinanderliegen, ist der Vergleich der Agentenwerte untereinander nicht
sauber; der Vergleich jeder Zeile gegen den eigenen Benchmark ist es. Und der
sagt: **der zweite Merkmalssatz trägt den Befund, nicht der erste.**

Daraus folgt eine konkrete Konsequenz für die Lieferung: die zehn neuen
Features müssen nach MQL5, sonst ist dieser Befund nicht handelbar.

**Das ist erledigt.** `RLFeatures.mqh` rechnet alle zwanzig Features, die
Parität ist auf Ebene 2 nachgewiesen (4.000 echte H1-Bars, jede Spalte
einzeln; und auf dem echten Export 500 Beobachtungen, 0 außer Toleranz,
größte Abweichung 2,35e-07), und `assert_features_portable` lässt den Export
jetzt durch. Zwei echte Fehler kamen dabei heraus — eine zerstörte laufende
Summe in `RLSma`, die `atr_regime` leer werden ließ, und ein Faktor 1000 in
den Zeitstempeln des Testharness, der die vier Zeitfeatures konstant machte.
Beide in `docs/PARITY.md` beschrieben.

Was damit **nicht** erledigt ist: der Export enthält eine PPO-Policy, der
Befund steckt in einem Klassifikator. Siehe unten, Punkt 3, und
`docs/RUNBOOK_DEMO_LIVE.md` Bedingung 0.13.

### Was diesen Befund noch nicht zu einem Ergebnis macht

1. **Die Variantenzahl.** `scripts/13_overfitting_report.py` zählt 23
   protokollierte Varianten. Die Streuung ihrer Mediane ist 0,945, die
   erwartete Maximal-Sharpe bei 23 nutzlosen Varianten damit +1,148 — +1,45
   liegt um 0,30 darüber. Zählt man die 48 geprüften Signaltest-Kombinationen
   mit, auf deren Grundlage überhaupt hier gesucht wurde, steigt die Latte auf
   **+2,276**, und der Befund liegt **darunter**. Ob er die Latte reißt, hängt
   also davon ab, wie man zählt — und genau deshalb gibt es den gesperrten
   Block.
2. **Der Referenzkurs** des relativen Profils ist eine Annahme. Fällt er
   anders aus, skalieren alle Kosten proportional.
3. **Es ist kein PPO-Agent**, sondern ein Klassifikator, der nur die letzte
   Bar sieht. Als Diagnose gedacht, ist er jetzt der bessere Wert — was für
   sich genommen ein Befund über PPO ist. Für die Lieferung ist es der
   wichtigste offene Punkt: der EA lädt eine PPO-Policy als ONNX, und
   `export_policy` kann einen Gradient-Boosting-Klassifikator nicht
   exportieren. Solange das so bleibt, trägt das auslieferbare Artefakt den
   Befund nicht.
4. **Der gesperrte Out-of-Sample-Block ist unangetastet.** Er ist der einzige
   Test, der keine Mehrfachtest-Korrektur braucht, und er ist einmal
   verwendbar.

## PPO mit dem zweiten Merkmalssatz: der Vergleich auf identischen Folds

Die zehn Features, die den Befund tragen, waren in der PPO-Kette nicht
erreichbar — `--features` gab es nur in Skript 11 und im Leakage-Audit. Mit
`--features beide`, `tickmill_relativ` und 6 Bars Mindesthaltedauer, 12
Folds, Seed 42, 60.000 Schritte je Fold:

| | PPO (20 Features) | Überwacht (boosting) | Buy-and-Hold |
|---|---|---|---|
| Sharpe, Median über dieselben 12 Folds | **+0,44** | **+1,45** | +0,27 |
| Streuung über die Folds | 1,82 | 2,38 | 2,51 |
| Standardfehler des Medians | 0,53 | 0,69 | — |
| Folds besser als Buy-and-Hold | **8 / 12** (p = 0,19) | 6 / 12 (p = 0,61) | — |
| Trades je Fold, Median | 128 | 206 | 1 |

Gerechnet mit `scripts/15_ppo_vs_supervised.py`, das die Folds über die
Zeitstempel der Testfenster zuordnet und abbricht, wenn Buy-and-Hold auf
einem Paar nicht übereinstimmt.

**Der Vorzeichentest ist unentschieden: 6 zu 6, p = 0,61.** Der höhere Median
des Klassifikators kommt aus wenigen großen Folds (+23,0 % und +13,4 %
Rendite in zwei Fenstern), nicht aus Gleichmäßigkeit — seine Streuung ist
größer als die von PPO, und gegen Buy-and-Hold gewinnt er auf diesen Fenstern
seltener als PPO.

### Damit ist eine frühere Aussage überholt

Der Satz „der Klassifikator ist der bessere Wert, und das ist ein Befund über
PPO" stand auf einem Vergleich zweier Berichte mit verschiedenem Purge — und
damit verschiedenen Fenstern und verschiedenen Benchmarks (B&H +0,38 gegen
+1,01). Auf identischen Fenstern verschwindet der Unterschied.

Das ist auch für die Lieferung günstig: PPO ist die exportierbare Seite, und
sie ist nicht nachweisbar schlechter. Die Exportlücke (Runbook 0.13) ist damit
kleiner als zuvor beschrieben — sie bleibt, weil das höchste gemessene
Einzelergebnis beim Klassifikator liegt, aber sie ist kein Hindernis mehr für
eine Entscheidung über PPO.

### Was dieser Lauf nicht zeigt

Ein Seed, 12 Folds, eine Reward-Variante. 8 von 12 ist eine Mehrheit, aber
p = 0,19: mit Münzwurf vereinbar. Bei einem Standardfehler von 0,53 auf dem
Median ist +0,44 nicht von +0,27 zu unterscheiden.

## Overfitting-Bilanz

Stand nach allen Läufen dieses Projekts, gerechnet mit
`scripts/13_overfitting_report.py`:

| | |
|---|---|
| Protokollierte Läufe | 1.021 |
| Protokollierte Varianten (Seeds und Folds zählen nicht) | **52** |
| Streuung der Variantenmediane | 0,860 |
| Erwartete Maximal-Sharpe bei 52 nutzlosen Varianten | **+1,971** |
| Bester gemessener Median | +1,452 |
| **Deflationierte Sharpe-Ratio** | **0,037** |

**Der beste Befund liegt unter der Latte.** Mit der Zahl der Versuche
erklärbar.

Das ist keine Korrektur eines Rechenfehlers, sondern die Folge der
fortgesetzten Suche. Bei 23 protokollierten Varianten lag die Latte bei
+1,148, und +1,45 lag 0,30 darüber. Jeder weitere Lauf — die
v1-Ablation, die Kostenfaktoren 2/3/5, logreg, der PPO-Lauf mit zwanzig
Features — hat die Latte gehoben, ohne den Befund zu heben. Genau dafür wird
gezählt.

Ein Mangel in der Zählung war allerdings einer: Walk-Forward-Notizen
beginnen mit „Fold N", und das Suchmuster traf das nicht, weshalb jeder Fold
als eigene Variante zählte — 166 statt 52, Latte +7,93. Das war eine
Falschwarnung und ist behoben, mit Test.

Der Standardfehler der annualisierten Sharpe beträgt bei 2.160 H1-Bars
±2,01 je Fold und sinkt nur mit der Wurzel aus der Foldzahl: ±0,58 bei 12
Folds, ±0,41 bei 24. Jede Aussage über einen Unterschied von weniger als
einem Standardfehler ist keine.

## Was dieses Ergebnis nicht bedeutet

* **Nicht**, dass die Pipeline falsch ist. Sie ist mehrfach gegengeprüft: 287
  Tests, acht Mutationstests auf dem MQL5-Code, ein ausführbarer
  Leakage-Audit mit acht Prüfungen auf beiden Merkmalssätzen, Parität auf 500
  Beobachtungen mit allen zwanzig Features. Sieben echte Fehler kamen dabei
  heraus (`docs/LEAKAGE_FINDINGS.md` Befunde 16–20, `docs/PARITY.md`) — und
  zwei in der eigenen Buchführung, beide hier beschrieben.
* **Nicht**, dass RL für Trading nicht funktioniert. Es heißt: mit diesen
  zwanzig Merkmalen, diesem Timeframe und diesen Kosten ist kein Vorteil
  nachweisbar, der die Zahl der Versuche übersteht.
* **Nicht**, dass es nichts gefunden hat. Der Permutationstest ist eindeutig:
  die Features tragen Information (AUC 0,561 gegen 0,504 auf gemischten
  Zielen, 5,9 Standardfehler, 10 von 10 Folds). Sie reicht nicht sicher über
  die Kosten.
* **Nicht**, dass ein anderer Timeframe es löst. Der Vergleich über M15 bis
  D1 ist gerechnet: keine der 15 Kombinationen schlägt Buy-and-Hold in der
  Mehrheit der Folds. Auf D1 verliert der Agent am wenigsten, weil er dort
  am seltensten handelt.
* **Nicht**, dass der zuletzt gemessene PPO-Lauf ein Vorteil ist. 8 von 12
  Folds besser als Buy-and-Hold ist eine Mehrheit, aber p = 0,19, und der
  Median liegt innerhalb eines Standardfehlers am Benchmark.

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

## Der gesperrte Out-of-Sample-Block: einmal gemessen, Ergebnis negativ

Freigegeben vom Auftraggeber, gemessen am 2026-12-10, protokolliert als
`kind="oos"`. **Der Block ist damit verbraucht.**

Variante, vorher festgelegt: PPO, H1, alle zwanzig Features, Reward `pnl`,
Profil `tickmill_relativ`, Mindesthaltedauer 6 Bars, 60.000 Schritte je Seed.
Trainiert auf 2017-09-01 bis 2025-03-20, Seed und Zwischenstand gewählt
ausschließlich über die Validierung 2025-04-05 bis 2025-07-04 (Seed 42,
Validierungs-Sharpe +2,33 von drei Seeds). Block: 2025-07-19 bis 2026-12-08,
12.169 Bars.

| | Sharpe | Rendite | Max-DD | Trades | Kosten |
|---|---|---|---|---|---|
| **Agent (PPO)** | **−1,43** | **−86,80 %** | 88,4 % | 710 | 2.364 USD |
| Buy-and-Hold | −1,29 | −83,31 % | 89,7 % | 1 | 3 USD |
| Zufallspolicy, Mittel | −0,62 | −59,87 % | 74,0 % | 1.559 | 5.225 USD |
| Dauerhaft flat | ±0,00 | ±0,00 % | 0,0 % | 0 | 0 USD |
| **Dauerhaft short** | **+1,34** | **+60,38 %** | 20,0 % | 1 | 3 USD |

Der Block ist ein schwerer Bärenmarkt: BTC fällt von 117.840 auf 47.328 USD.
Deshalb ist „schlägt der Agent Buy-and-Hold" hier die falsche Frage — beide
verlieren fast alles. Die konstanten Politiken beantworten die richtige: der
Agent **kann** short, hat es aber nicht getan, und liegt am Ende unter
stillem Halten in einem Markt, der um 60 % fiel.

### Was das statistisch belegt, und was nicht

Bei 12.169 Bars beträgt der Standardfehler der annualisierten Sharpe **±0,85**.
Daran gemessen:

* Agent gegen Buy-and-Hold: −0,14 Sharpe = **−0,17 Standardfehler**. Dieser
  Block belegt **nicht**, dass der Agent schlechter ist als Buy-and-Hold.
* Agent gegen Null: −1,43 = −1,69 Standardfehler. Auch das ist keine
  Zweifel-ausschließende Aussage.
* Agent gegen dauerhaft short: −2,77 = −3,3 Standardfehler. Das ist deutlich,
  aber `dauerhaft short` wurde **nach** dem Blick auf den Block als bester
  Vergleich erkannt — eine beschreibende Größe, kein Test.

Was der Block also leistet: er bietet **keine Stütze für einen Vorteil**. Der
im Walk-Forward gemessene Vorsprung (Median +0,44, 8 von 12 Folds, p = 0,19)
hat sich nicht wiederholt. Was er nicht leistet: ein Beweis, dass das
Verfahren schlechter ist als Halten. Eine einzelne Messung über 1,4 Jahre kann
das nicht, und das stand vor der Messung fest, nicht danach.

Die praktische Aussage braucht keine Signifikanz: **−86,8 % Eigenkapital.**

### Der Zähler ist jetzt versioniert

Die Sperre hing am Experiment-Protokoll, und das liegt unter `artifacts/` und
ist gitignored. In einem frischen Klon hätte es leer dagestanden: der
verbrauchte Block hätte als unbenutzt gegolten und wäre ein zweites Mal
messbar gewesen -- genau der Fehler, den die Sperre verhindern soll. Der
Zähler steht darum zusätzlich in `oos_usage.json` im Projektwurzelverzeichnis,
eingecheckt, und `14_final_oos.py` sperrt, wenn **eine** der beiden Quellen
eine Verwendung kennt. Ein unlesbarer Zähler sperrt ebenfalls.

### Zwei Dinge zur Buchführung

Der erste Durchlauf stürzte **nach** der Ergebnisausgabe ab, beim Formatieren
der Zufallspolicy-Zeile (`RandomPolicyResult` hat kein `.sharpe`). Protokoll
und Bericht blieben dadurch leer, der Block war formal unverbraucht. Nach dem
Fix wurde derselbe Lauf mit denselben Seeds wiederholt; Agent-Sharpe und
Rendite waren auf die zweite Dezimale identisch (−1,43 / −86,80 %), was die
Determinismus-Annahme stützt. Beide Durchläufe sind hier genannt, weil „einmal
gemessen" sonst eine Behauptung ohne Grundlage wäre.

Der Drawdown von 88,4 % ist **nicht**, was der EA erzielt hätte.
`train.evaluate_model` läuft bewusst ohne Drawdown-Stopp, damit Agent und
Benchmarks denselben Zeitraum abdecken; der EA wäre bei `InpMaxDrawdownPct`
ausgestiegen. Das Skript warnt jetzt, wenn der gemessene Drawdown über dem
konfigurierten Stopp liegt.

## Der Long/Flat-Regimefilter: der Drawdown, nicht die Rendite

`scripts/16_regime_filter.py`. Das ist die Antwort auf ein kostendominiertes
Problem, und sie dreht die Frage um.

Die Diagnose lautete: zehn bis zwanzig Preis- und Volumenmerkmale tragen auf
H1 kaum Richtungsinformation, die Kostenhürde liegt bei 51,8 % Trefferquote,
und der Agent war mit 710 Trades je Fenster kostendominiert. Daraus folgt
nicht "mehr Modell", sondern **weniger Trades und weniger Zeit im Markt**:

* Ein Regime zu erkennen ist leichter als eine Richtung vorherzusagen. Trend
  und Volatilität sind weit stärker autokorreliert als Returns.
* 7 bis 67 Trades über acht Jahre statt 710 je Testfenster. Die
  Transaktionskosten fallen von 2.364 USD auf 6 bis 81 USD.
* Rund 50 bis 60 % Zeit im Markt statt 100 %. Auf einem Krypto-CFD mit 10 %
  Swap pro Jahr ist das der größte einzelne Kostenposten eines
  Buy-and-Hold-Halters, nicht ein Nebeneffekt.
* Short bleibt aus. Gegen die historische Drift von BTC zu setzen ist die
  Wette, die der Agent auf dem gesperrten Block verloren hat.

### Die Regel ist nicht auf diesen Daten gefittet

Gemessen wird die Regel aus Faber (2007), *A Quantitative Approach to
Tactical Asset Allocation*: long, wenn der Schlusskurs über dem
200-Tage-Durchschnitt liegt, sonst flat. Die 200 Tage sind von außen
vorgegeben. Das ist der Punkt -- eine Regel ohne freie Parameter erhöht die
Overfitting-Latte um **eine** Variante, weil es nichts zu suchen gab.

Die Spanne 50 bis 400 Tage wird mitgemessen, aber **nicht zur Auswahl
benutzt**. Sie beantwortet die Frage, die von Anfang an gestellt war: hält
das Ergebnis über eine breite Parameterspanne, oder steht es auf einem Grat?

### Ergebnis, Entwicklungsbereich, Profil `tickmill_relativ`

Standardfehler einer Sharpe-Schätzung ±0,36.

| TF | Sharpe Median der Spanne | B&H | MaxDD Median | B&H | Rd/DD Median | B&H |
|---|---|---|---|---|---|---|
| D1 | +0,62 | +0,44 | **22,8 %** | 36,3 % | **+3,28** | +1,47 |
| H4 | +0,53 | +0,49 | **27,9 %** | 40,2 % | **+2,27** | +1,77 |
| H1 | +0,55 | +0,56 | **24,0 %** | 37,6 % | **+2,77** | +2,26 |

Das vorregistrierte 200-Tage-Fenster liegt beim Sharpe gleichauf mit
Buy-and-Hold: −0,03 / −0,07 / −0,08, also −0,1 bis −0,2 Standardfehler. **Der
Filter hebt den Sharpe nicht.**

Was er hebt, ist der Maximalverlust, und zwar über die ganze Spanne:

* **D1: 7 von 7 Fenstern unter Buy-and-Hold.** 16,6 bis 32,3 % gegen 36,3 %.
* H4: 6 von 7. H1: 6 von 7.
* Über alle drei TFs: **19 von 21 Fenster/TF-Kombinationen.**

Das ist keine Auswahl, sondern eine Aussage über die gesamte Spanne. Der
Median liegt rund ein Drittel unter Buy-and-Hold.

### Warum ein geringerer Drawdown Rendite ist

Spread, Kommission und Swap sind proportional zur Lotgröße. Rendite und
Maximalverlust skalieren also gemeinsam, und `Rendite / MaxDD` ist
skalenfrei. Wer den Filter auf dasselbe Verlustbudget hochskaliert, das
Buy-and-Hold ohnehin verbraucht, bekommt genau diesen Faktor an Rendite:
auf D1 das 2,2-fache (+3,28 gegen +1,47), auf H1 das 1,2-fache.

Für ein gehebeltes CFD-Konto ist das kein Feinschliff. Der Maximalverlust ist
die Größe, die den Kontostopp auslöst und die Margin-Nachforderung
bestimmt -- Bedingung 0.5 im Runbook hängt daran.

### Was dieser Befund nicht ist

* **Kein Ersatz für eine Out-of-Sample-Prüfung.** Gemessen ist der
  Entwicklungsbereich. Der gesperrte Block ist verbraucht und wurde auch
  nicht für einen Blick geöffnet; ein zweiter Zugriff auf bekannte Daten
  bleibt ein zweiter Zugriff, selbst bei einer Regel ohne freie Parameter.
* **Kein Ergebnis von PPO oder vom Klassifikator.** Hier lernt nichts. Genau
  das ist seine Stärke -- es gibt nichts zu überfitten -- und seine Grenze:
  er sagt nichts darüber, ob ein gelerntes Modell dasselbe könnte.
* **Kein Sharpe-Vorteil.** Wer den Filter wegen eines höheren Sharpe
  einsetzen will, hat die falsche Zahl angesehen.
* Die 50-Tage-Variante ist in allen drei TFs die beste (+0,82 / +0,84 /
  +0,84). Dieser Wert ist **nachträglich aus der Spanne herausgesehen** und
  darf nicht als Ergebnis gelten. Wer ihn nimmt, zählt sieben Varianten statt
  einer.

### Was als nächstes trägt

Der Filter ist die handelbare Hälfte. Die andere Hälfte wäre, ihn als
Positionsgrößen-Overlay über ein gelerntes Modell zu legen statt als
Ersatz: das Modell entscheidet die Richtung, der Filter das Risikobudget.
Dafür braucht es eine neue, unverbrauchte Historie -- ab dem 2026-12-09, bei
H1 rund 1,4 Jahre für ein Fenster mit ±0,85.

## Das Overlay: Modell entscheidet die Richtung, Filter das Budget -- und es trägt nicht

`scripts/17_overlay.py`, `rlmt5/overlay.py`. Das war der naheliegende nächste
Schritt, und er ist gemessen und negativ.

Die Idee: der Klassifikator trägt eine Richtung (Median +1,45 Sharpe über 24
Folds), der Regimefilter senkt den Maximalverlust. Das sind verschiedene
Größen — also das eine über das andere legen statt sie gegeneinander zu
stellen. Das Modell entscheidet die Richtung, der Filter das Risikobudget.

**Vorregistriert, vor der ersten Messung festgelegt:** Regel `agreement` —
Position nur, wenn Modell und Regime in dieselbe Richtung zeigen, sonst flat.
Das folgt aus der Rollenverteilung, ein Budget kann Risiko nur wegnehmen, nie
hinzufügen. SMA-Fenster 200 Tage (Faber 2007). Rest: die Konfiguration, die
den Vergleichswert erzeugt hat — Horizont 6, Mindesthaltedauer 6h, beide
Merkmalssätze, Schwelle 0, Profil `tickmill_relativ`.

### Ergebnis, H1, 24 Folds, SE des Medians ±0,41

| Regel | SMA | Sharpe~ | Rend~ | MaxDD~ | Rd/DD~ | imMarkt | gegen Messlatte |
|---|---|---|---|---|---|---|---|
| **model_only** | — | **+1,45** | **+3,4 %** | 8,7 % | **+0,71** | 100 % | Messlatte |
| agreement | 50 | +1,31 | +3,3 % | 7,1 % | +0,68 | 50 % | −0,14 (−0,3 SE) |
| agreement | 100 | +1,01 | +3,2 % | **5,2 %** | +0,51 | 50 % | −0,44 (−1,1 SE) |
| agreement | 200 | +0,55 | +1,6 % | 6,2 % | +0,23 | 50 % | **−0,90 (−2,2 SE)** |
| agreement | 400 | +0,65 | +2,1 % | 6,1 % | +0,34 | 54 % | −0,80 (−1,9 SE) |
| veto_long | 50 | +0,43 | +1,9 % | 7,9 % | +0,18 | 74 % | −1,02 (−2,5 SE) |
| veto_long | 100 | +1,11 | +2,2 % | 7,8 % | +0,58 | 76 % | −0,35 (−0,8 SE) |
| veto_long | 200 | +0,75 | +1,9 % | 7,8 % | +0,32 | 78 % | −0,70 (−1,7 SE) |
| veto_long | 400 | +0,72 | +2,0 % | 9,0 % | +0,38 | 88 % | −0,73 (−1,8 SE) |

`Rd/DD~` ist der Median der foldweisen Verhältnisse, nicht Median durch
Median.

**Keine der acht Overlay-Varianten schlägt die Messlatte.** Nicht beim
Sharpe, nicht bei der Rendite, und — das ist der Punkt — **auch nicht bei
`Rendite/Maximalverlust`**, der Kennzahl, mit der ich den Filter einen
Abschnitt höher verteidigt habe. `model_only` hat mit +0,71 den höchsten Wert
von allen neun. Die vorregistrierte Regel liegt bei +0,23.

### Warum es standalone trägt und als Overlay nicht

Der Unterschied ist kein Zufall, er folgt aus der Rolle des Filters.

* **Standalone** ersetzt der Filter eine Position, die *keinen* Vorteil hat:
  dauerhaft long. Die Hälfte davon wegzunehmen kostet keinen Vorteil, spart
  aber Swap und schneidet die Abstürze weg. Reiner Gewinn.
* **Als Overlay** nimmt er die Hälfte der Positionen weg, die *den Vorteil
  tragen*. Die Richtung des Modells wirkt auf wenigen Bars, die des
  200-Tage-SMA auf Quartalen — die beiden sind weitgehend unabhängig, also
  vetoed der Filter die vorteilhaften Positionen ungefähr so oft wie die
  anderen. Der Vorteil halbiert sich mit der Zeit im Markt, der
  Maximalverlust nicht im gleichen Maß.

Der Maximalverlust fällt tatsächlich: bei `agreement`/100d auf 5,2 % gegen
8,7 %, und in 19 von 24 Folds unter der Messlatte. Nur reicht es nicht, weil
die Rendite stärker fällt. **Die Hypothese "weniger Risiko zu gleicher
Rendite" ist widerlegt, nicht bestätigt.**

Der Vorzeichentest zeigt dasselbe aus einem anderen Winkel: `agreement`/200d
liegt in 13 von 24 Folds über der Messlatte (p = 0,419) und beim Median
trotzdem −0,90 darunter. Es gewinnt also etwas häufiger und verliert dafür
deutlich größer — das Gegenteil von dem, was ein Risiko-Overlay leisten soll.

### Variantenzählung

Die neun Kombinationen sind je Fold protokolliert. Der Variantenzähler steigt
damit von 52 auf **61**, die Latte von +1,971 auf **+2,107**. Der beste
gemessene Median ist weiterhin +1,452 — der Klassifikator ohne Overlay, also
derselbe Wert wie vorher. Deflationierte Sharpe 0,012.

Der Regimefilter aus dem Abschnitt davor ist in diesem Zähler **nicht**
enthalten: er läuft über den ganzen Entwicklungsbereich statt über Folds, und
sein Eintrag würde den foldbasierten Bericht verwässern. Von Hand gezählt
sind es +1 vorregistrierte Variante, oder +7, wenn man aus der Spanne
auswählt.

### Was gültig bleibt

Zwei Dinge, die diese Messung nicht umwirft:

1. **Der Filter als Ersatz für Buy-and-Hold** steht unverändert: 19 von 21
   Fenster/TF-Kombinationen mit geringerem Maximalverlust, eine Regel ohne
   freie Parameter.
2. **Die Gleichheitsprüfung.** `tests/test_overlay.py` belegt, dass die
   vorab gerechnete Aktionsfolge des Klassifikators bis auf 1e-9 dasselbe
   liefert wie ein Durchlauf im Environment. Das Overlay rechnet also auf
   genau dem Modell, das gemessen wurde, und nicht auf einem anderen.

Für PPO ist dieses Overlay **nicht** gemessen und mit diesem Code auch nicht
messbar: PPOs Beobachtung enthält den Zustand, seine Aktionsfolge hängt also
davon ab, was das Overlay vorher getan hat. Das bräuchte einen Eingriff im
Environment. Nach diesem Ergebnis lohnt er nicht.

## Die kostenbewusste Schwelle: hergeleitet statt gewählt -- und neutral

`scripts/18_cost_aware.py`, `rlmt5/costaware.py`.

Die Diagnose des gescheiterten Overlays sagte, *wonach* gefiltert werden muss:
nicht nach einem fremden Signal, sondern nach dem Vorteil des Modells selbst,
gemessen gegen die Kosten. Die Hürde ist hergeleitet, nicht gewählt:

    p* = 0,5 + k / (2m)   →   nötiger Abstand zu 0,5:   e = k / (2m)

`k` sind die Round-Trip-Kosten, `m` die erwartete absolute Bewegung über den
Horizont, beides als Anteil des Nominals. Beides schwankt je Bar — `k` beim
festen USD-Spread um den Faktor 15 über den Kursbereich, `m` mit der
Volatilität. Die Schwelle wird darum **je Bar gerechnet** statt einmal
gewählt: in ruhigen Phasen verlangt sie mehr Vorteil, in bewegten weniger.

**Gefittet wird genau ein Skalar je Fold**, auf dem Trainingsfenster mit
demselben Horizontabschnitt wie das Ziel des Klassifikators: das Verhältnis
von mittlerer Bewegung über `h` Bars zu `ATR/Kurs`. Ihn zu raten wäre eine
versteckte Wahl. Gemessen liegt er bei 1,10 bis 1,18 — eine Irrfahrt ergäbe
1,96, die Bewegung über 6 Bars ist also deutlich kleiner als die ATR-Spanne
erwarten lässt.

### Ergebnis, H1, 24 Folds, SE des Medians ±0,41

Gerechnete Schwelle im Median 2,24 Prozentpunkte über 0,5, Round-Trip-Kosten
0,0388 %.

| Schwelle | Sharpe~ | Rend~ | MaxDD~ | Rd/DD~ | Trades~ | imMarkt | > B&H | positiv |
|---|---|---|---|---|---|---|---|---|
| **fest 0 (Messlatte)** | **+1,45** | +3,4 % | 8,7 % | **+0,71** | 214 | 100 % | 14/24 (p 0,271) | 18/24 (p 0,011) |
| fest 0,05 | +1,38 | +3,1 % | **6,0 %** | +0,63 | 218 | 61 % | 15/24 | 18/24 |
| fest 0,10 | +1,23 | +2,1 % | 7,3 % | +0,48 | 162 | 31 % | 12/24 | 15/24 |
| gerechnet ×0,5 | +0,86 | +1,9 % | 9,8 % | +0,35 | 219 | 90 % | 11/24 | 16/24 |
| **gerechnet ×1** | +1,16 | +3,2 % | 8,7 % | **+0,71** | 222 | **81 %** | **17/24 (p 0,032)** | **19/24 (p 0,003)** |
| gerechnet ×2 | +1,28 | +3,7 % | 8,8 % | +0,56 | 214 | 63 % | 14/24 | 17/24 |

**Die vorregistrierte Schwelle verbessert den Sharpe nicht.** +1,16 gegen
+1,45, also −0,29 oder −0,7 Standardfehler, und foldweise besser in 12 von 24
(p = 0,581) — ein Münzwurf. Auf `Rendite/Maximalverlust` ist sie exakt neutral:
+0,71 gegen +0,71, Differenz +0,00.

Was sie bringt, ist eines: **dasselbe risikobereinigte Ergebnis bei 81 %
statt 100 % Zeit im Markt.** Das ist kein Sharpe-Gewinn, aber 19 % weniger
Kapital im Risiko und entsprechend weniger Swap. Zwei Nebenzahlen fallen
besser aus — 17 von 24 Folds über Buy-and-Hold statt 14 (p = 0,032), 19 von 24
positiv statt 18 (p = 0,003). Beide sind **nicht** der vorregistrierte
Vergleich, und beide sind nicht unabhängig von der Messlatte: dasselbe Modell,
dieselben Folds.

### Ein mechanischer Vorbehalt

Die Schwelle wird aus der ATR gerechnet, und `atr_rel` sowie `atr_regime`
gehören zu den zwanzig Merkmalen des Modells. Der Filter ist damit **nicht
unabhängig** von dem, was das Modell sieht: er kann das Modell gerade dort
unterdrücken, wo es selbst auf Volatilität reagiert. Das ist keine Leakage —
jede Bar sieht nur ihre Vergangenheit, `tests/test_costaware.py` prüft das
durch Veränderung der Zukunft — aber es erklärt, warum eine hergeleitete
Schwelle nicht automatisch besser ist als eine feste.

### Zwei Fehler in meiner eigenen Buchführung

Beide gefunden, weil der Variantenbericht nach diesem Lauf unplausibel aussah.

1. **Probeläufe zählten doppelt.** Ein Lauf mit 3 Folds und der spätere mit 24
   teilen denselben Variantenschlüssel, also zählten die Folds 1 bis 3
   zweimal. Der Bericht wies dadurch einen Median von **+1,580** als bestes
   Ergebnis aus, obwohl der wahre 24-Fold-Median **+1,452** ist. 42 doppelte
   Messungen, jetzt über `dedupe_folds` entfernt — Schlüssel ist (Variante,
   Foldnummer), der spätere Lauf gewinnt, Einträge ohne Foldnummer bleiben
   alle stehen. Drei Tests.
2. **Die deflationierte Sharpe rechnete auf einer Beobachtung.** Die neuen
   Einträge trugen kein `n_observations`, der Bericht meldete „gerechnet auf 1
   Beobachtungen" und eine DSR von 0,000. Jetzt tragen `17_overlay` und
   `18_cost_aware` die Testfenstergröße mit: 51.840 Beobachtungen, DSR 0,030.

### Variantenbilanz

67 Varianten, Latte **+2,225**, bester gemessener Median **+1,452** — der
Klassifikator ohne jede Schwelle, also derselbe Wert wie vor beiden
Versuchen. Deflationierte Sharpe 0,030.

Eine Beobachtung am Rand, die für sich spricht: derselbe Klassifikator wird
jetzt über drei unabhängige Codepfade gemessen — `11_supervised_baseline`,
`17_overlay` als `model_only` und `18_cost_aware` als `fest 0.00` — und alle
drei liefern **+1,452 bei Streuung 2,08**. Das ist eine Konsistenzprüfung, die
nicht geplant war. Sie bläht den Variantenzähler um 2 auf, weil dieselbe
Hypothese unter drei Schlüsseln steht; das ist konservativ und bleibt so
stehen.

## Wie viel Information das Validierungsfenster trägt -- und meine eigene Fehlmessung

Nach dem gescheiterten Versuch, PPO über Gamma und die Modellauswahl zu verbessern, habe
ich die Frage dahinter gemessen: wie gut sagt die Validierungs-Sharpe die Test-Sharpe
voraus? Davon hängt ab, ob **irgendeine** Auswahlregel auf dem Validierungsfenster etwas
verbessern kann.

### Zuerst eine zu schwache Messung

Mein erster Wert war Pearson **+0,057** auf n=24 Paaren (p = 0,796, 95 %-Intervall
[-0,35, +0,45]), aus zwei Läufen. Daraus habe ich geschlossen, Validierung und Test seien
"praktisch unkorreliert" und keine Auswahlregel könne helfen. **Dieser Schluss war
falsch -- die Messung war zu schwach, um ihn zu tragen.** Das Intervall reichte bis +0,45;
es schloss einen brauchbaren Zusammenhang gar nicht aus.

### Gebündelt über alle Läufe, und dann zerlegt

Alle Walk-Forward-Berichte liefern 294 Paare aus 23 Konfigurationen:

| | Pearson | n | erklärte Varianz |
|---|---|---|---|
| gepoolt, Gruppen ignoriert | **+0,810** | 294 | 65,6 % |
| **zwischen** den Konfigurationen (Gruppenmittel) | **+0,997** | 23 | — |
| **innerhalb** einer Konfiguration (je Gruppe zentriert) | **+0,255** [+0,14, +0,36] | 294 | **6,5 %** |

Die gepoolten +0,810 sind ein Artefakt und kein Befund. Sie entstehen daraus, dass ganze
Konfigurationen in Validierung **und** Test kaputt sind: M15 mit `pnl` liegt im Mittel bei
Validierung -40,1 und Test -36,7, M30 bei -14,2 und -14,3, H1 mit festem USD-Spread bei
-8,1 und -8,3. Dass ein kaputter Lauf auf beiden Hälften kaputt ist, sagt nichts über
Auswahlgüte. Deshalb ist r = +0,997 zwischen den Gruppen zwar sehr hoch, aber wertlos:
diese Konfigurationen sind längst verworfen.

Was bleibt, ist der Wert **innerhalb** einer Konfiguration: **r = +0,255**, Intervall
[+0,14, +0,36], also 6,5 % erklärte Varianz. Das ist schwach, aber **signifikant positiv** --
nicht null, wie ich bei n=24 geschlossen hatte.

Je Konfiguration einzeln (Auszug, nur mit mindestens 6 Paaren):

| Konfiguration | n | r |
|---|---|---|
| H1 `diff_sharpe` (24 Folds) | 48 | -0,03 |
| H1 `penalized` (24 Folds) | 48 | +0,14 |
| H1 `pnl` (24 Folds) | 48 | +0,35 |
| H1 `pnl` 20 Merkmale, relativ | 12 | +0,19 |
| H1 `pnl` mit Gamma- und Auswahl-Fix | 12 | +0,14 |

### Was daraus folgt, und was nicht

**Der Mindestabstand war der falsche Schluss.** Bei r = +0,255 trägt die Validierung
echtes Signal, und eine Hürde von einem Standardfehler wirft es weg. Genau das zeigte das
Ergebnis: mit Hürde lag der Test-Median bei **-0,38** gegen **+0,44** ohne, auf identischen
12 Fenstern, und die gewählte Schrittzahl fiel von 45.056 auf 20.480. Der Default steht
jetzt wieder auf `min_delta: 0.0`, mit dieser Begründung im Code; `"auto"` bleibt möglich.

**Eine Auswahl eines Gewinners bleibt trotzdem aussichtslos.** 6,5 % erklärte Varianz
heißt: wer aus mehreren Kandidaten den besten nach Validierung nimmt, wählt zu 93,5 % nach
Rauschen. Bei einem SE von ±2,01 je Fenster ist der Erwartungswert dieser Auswahl fast
vollständig Auswahlgewinn, nicht Modellgüte.

**Der Hebel, der bei r = +0,255 noch wirkt, ist einer, der keine Rangordnung braucht.** Ein
Ensemble über alle Seeds wählt nicht aus, sondern fasst zusammen. Der idiosynkratische Teil
der Streuung fällt mit etwa 1/sqrt(k), der gemeinsame bleibt. Umgesetzt in
`rlmt5/ensemble.py`, gemessen im nächsten Abschnitt.

**Eine Einschränkung, die das Ensemble nicht löst:** jedes einzelne Modell wählt seinen
Checkpoint weiterhin über das Validierungsfenster (Early Stopping). Diese Auswahl bleibt
denselben 6,5 % unterworfen. Das Ensemble entschärft nur die Auswahl **zwischen** Seeds.

**Und eine Klarstellung zu den bisherigen Zahlen:** alle neueren PPO-Läufe
(`mh6rel`, `v2mh6rel`, `gammafix`) liefen mit **einem** Seed. Die Seed-Auswahl in
`walkforward.py` betraf sie also gar nicht; sie betraf nur die frühen 24-Fold-Läufe mit
2 bis 4 Seeds. Das Ensemble ist damit ein **neuer Hebel**, nicht die Behebung eines Fehlers
in den Zahlen, auf denen die bisherigen Schlüsse beruhen.

## Das Seed-Ensemble: der Median steigt, aber aus dem falschen Grund

Ein Lauf, H1, 12 Folds, Seeds 42/1337/2024, 60.000 Schritte, `pnl`,
`tickmill_relativ`, 20 Merkmale, `min_holding 6h`, Gamma `auto`, `min_delta 0.0`.
Beide Zahlen kommen aus **demselben** Training, je Fold gepaart:

| Fold | Auswahl | Ensemble | Differenz | B&H |
|---|---|---|---|---|
| 0 | +4,55 | +2,76 | −1,78 | −2,15 |
| 1 | −0,22 | +0,74 | +0,96 | +0,43 |
| 2 | −0,64 | −0,31 | +0,33 | +0,11 |
| 3 | +0,55 | +0,58 | +0,02 | +1,96 |
| 4 | +1,44 | +1,21 | −0,23 | +0,65 |
| 5 | −0,59 | +5,73 | +6,32 | +5,09 |
| 6 | +1,27 | +2,84 | +1,57 | +4,05 |
| 7 | −1,41 | −2,17 | −0,77 | −1,92 |
| 8 | −2,45 | +0,67 | +3,12 | +1,67 |
| 9 | +2,84 | −0,31 | −3,15 | +0,04 |
| 10 | −1,62 | +1,16 | +2,78 | −0,89 |
| 11 | −3,38 | −2,65 | +0,73 | −3,62 |

| | Auswahl | Ensemble |
|---|---|---|
| **Median** | −0,40 | **+0,71** |
| Mittel | +0,03 | +0,85 |
| **Streuung (std)** | 2,15 | **2,16** |
| > B&H | 5/12 | **6/12** |
| positiv | 5/12 | 8/12 |
| Trades je Fenster | 141 | 144 |
| Zeit im Markt | 81,2 % | 86,5 % |

### Das vorregistrierte Kriterium ist nicht erfüllt

Verlangt waren **beide** Bedingungen: Median nicht niedriger **und** Streuung niedriger.
Der Median stieg um +1,11. Der Streuungsfaktor ist **1,003**, vorhergesagt waren 0,73 bis
0,89. **Kriterium nicht erfüllt.**

### Meine Vorregistrierung war an dieser Stelle falsch aufgesetzt

Das muss ich mir zuschreiben, nicht dem Ergebnis. `expected_variance_reduction` beschreibt
den **seedbedingten** Anteil der Streuung eines einzelnen Folds. Die Standardabweichung
**über die Folds** ist etwas anderes: sie wird vom Marktfenster bestimmt. Buy-and-Hold hat
über dieselben 12 Folds eine Streuung von **2,40** -- mehr als beide Agenten. Diese
Streuung kann kein Ensemble senken, weil sie nicht aus den Seeds kommt. Ich habe als
sekundäre Kennzahl die falsche Größe festgelegt, vor dem Lauf, und deute sie nachträglich
nicht in einen Erfolg um.

### Der Medianzuwachs ist überwiegend Marktkopplung

Entscheidend ist diese Zeile:

| | r mit Buy-and-Hold über die 12 Folds |
|---|---|
| Auswahl-Seed | **+0,104** |
| Ensemble | **+0,742** |

Das Ensemble folgt dem Marktfenster deutlich stärker als der ausgewählte Seed. Über diese
12 Folds lag der B&H-Median bei **+0,27**, also positiv. Eine Politik, die einem steigenden
Markt stärker folgt, erzielt dort eine höhere Sharpe, ohne besser zu sein.

Die Gegenprobe entscheidet: gegen Buy-and-Hold gewinnt das Ensemble in **6 von 12** Folds,
die Auswahl in 5 von 12. Am Maßstab, der zählt, hat sich nichts geändert.

Ein verstecktes Buy-and-Hold ist es dabei nicht: 144 Trades je Fenster, 11,6 Bars
Haltedauer, 86,5 % Zeit im Markt. Es handelt aktiv und ist trotzdem netto so long-lastig,
dass sein Fold-Ergebnis der Marktrichtung folgt.

### Statistische Einordnung

| | Wert |
|---|---|
| gepaarte Differenz je Fold, Mittel | +0,83 |
| Streuung der Differenz | 2,47 |
| SE des Mittels der Differenz | 0,71 |
| t bei 11 Freiheitsgraden | +1,16 |
| Vorzeichentest, Ensemble besser | 8/12, **p = 0,194** |

Bei einem SE des Medians von 0,58 wäre ein Unterschied unter 1,2 ohnehin nicht von Rauschen
zu trennen. +1,11 liegt knapp darunter, der Vorzeichentest liegt bei p = 0,194.

### Fazit

**Keine Verbesserung belegt.** Der Median steigt, aber das vorregistrierte Kriterium ist
nicht erfüllt, der Zuwachs ist nicht signifikant, und er kommt überwiegend aus stärkerer
Marktkopplung statt aus besseren Entscheidungen. Gegen Buy-and-Hold bleibt es bei 6 von 12.

Was das Ensemble dennoch zeigt: die Seed-Auswahl nach Validierung ist in diesem Lauf
**schlechter** als keine Auswahl (Median −0,40 gegen +0,71). Fold 0 ist das Lehrstück --
der ausgewählte Seed erreicht +4,55 bei einem SE von ±2,01, während das Ensemble +2,76
erzielt. Das ist die Auswahl-Lotterie in einer einzelnen Zahl. Für die bisherigen Befunde
ändert das nichts, weil alle neueren Läufe mit einem Seed liefen und gar keine Seed-Auswahl
hatten.

Buchführung: die 12 Ensemble-Messungen sind eine zweite Messung je Testfenster und stehen
im Protokoll (als `(nachgetragen)` gekennzeichnet, weil der laufende Prozess noch die
ältere Fassung des Skripts im Speicher hatte). Variantenzähler **67 → 70**, Latte
**+2,225 → +2,206**, bester gemessener Median unverändert **+1,452**, deflationierte Sharpe
0,033.

## Freigabestatus

| Bedingung | Stand |
|---|---|
| 0.2 Agent schlägt Buy-and-Hold in der Mehrheit der Folds | im Walk-Forward formal erfüllt (8 von 12), **auf dem gesperrten Block nicht** |
| 0.4 Deflationierte Sharpe über 0,95 | **nicht erfüllt**: 0,033 bei 70 Varianten, Latte +2,206 |
| 0.5 Vorteil hält bei doppeltem Spread | für PPO nicht erfüllt (Nulldurchgang bei Kostenfaktor 2,94); der Regimefilter handelt 10- bis 100-mal seltener und ist davon kaum betroffen |
| 0.10 Gesperrter Block einmal gemessen | **erledigt**, Ergebnis negativ |
| 0.11 Zeitversatz des Brokers bestimmt | offen, braucht MT5 |
| 0.13 Freigegebenes Modell ist das gemessene | hinfällig: es gibt kein freizugebendes Modell |

**Für den PPO-Agenten ist die Demo-Stufe nicht freigegeben.** Der gesperrte Block war die
einzige Prüfung ohne Mehrfachtest-Korrektur. Er ist verbraucht, und er hat
den Vorteil nicht bestätigt.

Der EA mit dem gelernten Modell soll auf kein Konto, auch nicht auf ein
Demokonto. Nicht wegen eines technischen Mangels — die Parität ist
nachgewiesen, die Pipeline ist geprüft — sondern weil kein belegter Vorteil
existiert.

**Der Long/Flat-Regimefilter ist davon getrennt zu bewerten.** Er hebt den
Sharpe nicht, senkt den Maximalverlust aber in 19 von 21 Fenster/TF-
Kombinationen, mit einer Regel ohne freie Parameter und einer Variante in der
Zählung. Gemessen ist der Entwicklungsbereich, nicht out of sample, also ist
auch er nicht freigegeben — aber er ist der einzige Befund im Projekt, der auf
einer breiten Parameterspanne gleichgerichtet ist und nicht von einer Auswahl
lebt. Für eine Freigabe fehlt ihm eine unverbrauchte Historie, nicht ein
besseres Modell.

### Was jetzt noch möglich wäre, und was es kostet

Alles Weitere braucht neue Daten oder einen neuen Ansatz, nicht weitere
Varianten auf denselben Daten. Jeder weitere Lauf hebt nur die Latte:

1. **Neue Historie abwarten.** Die Sperre lässt sich nicht zurücknehmen, aber
   Daten nach dem 2026-12-08 sind ein neuer, unverbrauchter Block. Bei H1
   braucht ein Fenster mit Standardfehler ±0,85 etwa 1,4 Jahre.
2. **Merkmale außerhalb von Preis und Volumen.** Der Permutationstest zeigt
   Information (AUC 0,561 gegen 0,504), die Kostenhürde liegt bei 51,8 %
   Trefferquote auf Horizont 6. Was fehlt, ist nicht Modellkapazität.
3. **Ein Markt mit niedrigeren relativen Kosten.** 0,0388 % je Round-Trip ist
   die Hürde; auf Spot-Börsen ohne Swap liegt sie tiefer.

Was sich nach dieser Messung **nicht** lohnt: weitere Reward-Varianten,
weitere Timeframes, weitere Hyperparameter. Das ist gerechnet, mehrfach, und
die Bilanz steht oben.

Das Overlay über ein gelerntes Modell ist gemessen und negativ: keine der
acht Varianten schlägt das Modell ohne Overlay, auch nicht bei
`Rendite/Maximalverlust`. Was bleibt, ist der Filter als **Ersatz** für
Buy-and-Hold, geprüft auf unverbrauchter Historie ab dem 2026-12-09.
