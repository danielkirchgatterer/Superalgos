# Wie viel von einem guten Ergebnis ist Zufall?

Dieses Dokument beantwortet eine einzige Frage: wenn eine Konfiguration auf
dem Validierungs- oder Testfenster gut aussieht, wie viel davon ist Können
und wie viel ist die Streuung der Messung selbst?

Die Antwort ist unbequem. Auf den hier verfügbaren Datenmengen ist die
Messung so verrauscht, dass sie eine mittelmäßige von einer guten Strategie
nicht zuverlässig unterscheidet. Alles Folgende ist der Versuch, damit
ehrlich umzugehen, statt den günstigsten Messwert zu berichten.

## 1. Der Standardfehler der Sharpe-Ratio

Für unkorrelierte Renditen ist der Standardfehler der annualisierten
Sharpe-Ratio näherungsweise

```
SE(Sharpe_ann) ≈ sqrt(bars_per_year / n_bars)
```

Eingesetzt für BTCUSD, 24/7, also 8.760 Bars pro Jahr auf H1:

| Fenster | Bars (H1) | SE | 95-%-Band bei wahrer Sharpe 0 |
|---|---|---|---|
| `val_window` 90 Tage | 2.160 | ±2,01 | −3,95 … +3,95 |
| 1 Jahr | 8.760 | ±1,00 | −1,96 … +1,96 |
| `test_window` 90 Tage | 2.160 | ±2,01 | −3,95 … +3,95 |
| gesperrter OOS-Block | 12.169 | ±0,85 | −1,66 … +1,66 |
| Trainingsfenster 540 Tage | 12.960 | ±0,82 | −1,61 … +1,61 |

**Lesart:** Eine auf dem 90-Tage-Validierungsfenster gemessene Sharpe von
+2,0 ist von einer wahren Sharpe von 0 nicht zu unterscheiden. Sie liegt
innerhalb eines Standardfehlers.

Auf längeren Timeframes wird es nicht besser, sondern nur anders verteilt:
`bars_per_year` sinkt proportional zu `n_bars`, der Quotient bleibt gleich.
Ein 90-Tage-Fenster hat auf D1 nur 90 Bars und auf H1 2.160 — der
Standardfehler ist in beiden Fällen ±2,01. Mehr Bars durch einen kürzeren
Timeframe kaufen keine statistische Sicherheit über dieselbe Kalenderzeit.
**Nur mehr Kalenderzeit hilft.**

## 2. Das Maximum vieler Ziehungen

Wird aus `N` Messungen das Maximum ausgewählt, ist der erwartete Höchstwert
auch dann positiv, wenn keine der Varianten irgendetwas kann. Näherung nach
Bailey und López de Prado, mit der Euler-Mascheroni-Konstante γ = 0,5772:

```
E[max] ≈ SE · [ (1−γ)·Φ⁻¹(1 − 1/N)  +  γ·Φ⁻¹(1 − 1/(N·e)) ]
```

Bei SE = ±2,01 (90-Tage-Fenster auf H1):

| Auswertungen / Varianten N | beste Sharpe, die reiner Zufall liefert |
|---|---|
| 8 | +2,94 |
| 24 | +3,99 |
| 98 | +5,08 |
| 196 | +5,56 |

Das ist der Grund, warum Early Stopping hier **nicht** auf dem einzelnen
Messwert arbeitet. Ein Lauf über 400.000 Schritte mit Auswertung alle 4.096
Schritte macht 97 Messungen. Der beste Wert aus 97 Ziehungen liegt allein
durch Zufall bei etwa +5. Wer ihn als Bestmodell speichert, speichert
Rauschen.

### Gegenmaßnahme: Glättung

`training.early_stopping.smoothing` (Standard 3) bewertet den Mittelwert der
letzten drei Auswertungen. Das wirkt doppelt:

- Der Standardfehler sinkt um √3 auf ±1,16.
- Die Zahl effektiv unabhängiger Ziehungen sinkt, weil aufeinanderfolgende
  Fenster überlappen.

Das erwartete Zufallsmaximum fällt damit von +5,08 auf **+2,92**. Das ist
immer noch hoch. Es ist eine Verbesserung, keine Lösung.

`tests/test_rewards_metrics.py::test_smoothing_ignores_single_lucky_evaluation`
hält das fest: eine Messreihe mit einem Ausreißer von +5 und einem späteren,
stabilen Abschnitt bei +2 wählt ohne Glättung den Ausreißer und mit Glättung
den stabilen Abschnitt.

## 3. Was als Variante zählt

`rlmt5/experiment_log.py` protokolliert jeden Lauf in
`artifacts/experiments.jsonl` und zählt:

- **`distinct_configs`** — verschiedene Fingerprints der Konfiguration. Das
  ist die Zahl, die in die Multiple-Testing-Korrektur eingeht.
- Timeframes, Reward-Varianten, Kostenprofile, Hyperparametersätze einzeln,
  damit sichtbar ist, *welche* Achse durchprobiert wurde.
- **Seeds zählen ausdrücklich nicht als Variante.** Mehrere Seeds derselben
  Konfiguration sind Wiederholungen einer Hypothese, nicht neue Hypothesen.
  Ihre Streuung ist eine nützliche Information über die Stabilität — nicht
  eine Gelegenheit, den besten Seed zu berichten.

Der Fingerprint deckt Timeframe, Reward, Kostenprofil, Features und
Hyperparameter ab. Ein Lauf, der nur den Seed ändert, erzeugt denselben
Fingerprint.

## 4. Deflationierte Sharpe-Ratio

`deflated_sharpe_ratio` gibt die Wahrscheinlichkeit, dass die beobachtete
Sharpe-Ratio echt und nicht das Maximum einer Lotterie ist. Sie wird nach
jedem Trainingslauf ausgegeben. Unter 0,95 steht eine Warnung im Log.

Zur Orientierung, bei einer Streuung der Sharpe über die Varianten von 0,5:

| getestete Konfigurationen | Sharpe, ab der das Ergebnis glaubwürdig wird |
|---|---|
| 5 | > 0,60 |
| 20 | > 0,95 |
| 100 | > 1,27 |
| 1.000 | > 1,63 |

## 5. Was daraus für dieses Projekt folgt

1. **Ein einzelnes gutes Testfenster ist kein Ergebnis.** Nur die Verteilung
   über alle Walk-Forward-Folds zählt, und auch die mit Vorsicht.
2. **Breite schlägt Spitze.** Eine Konfiguration, die über M15 bis D1 und
   über mehrere Kostenprofile hinweg mittelmäßig positiv ist, ist glaubhafter
   als eine, die auf genau einem Timeframe glänzt. `run_multi_tf.py` ist
   dafür da, nicht zum Finden des besten Timeframes.
3. **Die Random-Policy ist die eigentliche Messlatte**, nicht Buy-and-Hold.
   Gemessen auf dem H1-Testfenster erreichte der beste von 20 Zufallsseeds
   auf D1 +108,52 % mit Sharpe 1,02. Reines Rauschen, das als guter Agent
   durchgehen würde. Deshalb wird die Zufallsverteilung mit Quantilen
   ausgegeben und nicht nur ihr Mittelwert.
4. **Der gesperrte OOS-Block wird einmal angefasst.** Danach ist jede weitere
   Auswahl auf diesen Daten verzerrt. Mit SE ±0,85 ist selbst dieser Block
   kein Beweis, sondern nur das letzte Argument, das noch nicht verbraucht
   ist.

## 6. Was hier bewusst nicht behauptet wird

Dieses Projekt kann nicht zeigen, dass ein PPO-Agent auf BTCUSD nach Kosten
profitabel ist. Es kann zeigen, ob ein Ergebnis die Messlatte aus
Zufallspolitik und Buy-and-Hold überschreitet, und mit welcher Unsicherheit.
Bei den oben genannten Standardfehlern ist der Unterschied zwischen "schlägt
den Zufall" und "sieht so aus" oft nicht messbar. Wo das so ist, steht es im
Bericht.
