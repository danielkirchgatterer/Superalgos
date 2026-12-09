# Datenqualitätsbefund

Quelle: `data.binance.vision`, Spot-Klines BTCUSDT, M1-Monatsarchive, auf die
Ziel-Timeframes resampelt. Geladen am 2026-12-09, Zeitraum
**2017-09-01 bis 2026-12-08** (9,3 Jahre).

| TF | Bars | erwartet | Abdeckung | Lücken | fehl. Bars | größte | flach | Vol=0 | Segmente | nutzbar | verworfen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M5 | 973.456 | 975.168 | 99,82 % | 31 | 1.712 | 402 | 857 | 492 | 8 | 755.533 | 9 |
| M15 | 324.487 | 325.056 | 99,82 % | 30 | 569 | 134 | 42 | 32 | 8 | 252.012 | 7 |
| M30 | 162.244 | 162.528 | 99,83 % | 21 | 284 | 67 | 6 | 6 | 8 | 133.544 | 10 |
| H1 | 81.125 | 81.264 | 99,83 % | 12 | 139 | 34 | 2 | 2 | 9 | 77.084 | 12 |
| H4 | 20.293 | 20.316 | 99,89 % | 1 | 23 | 8 | 0 | 0 | 2 | 20.293 | 6 |
| D1 | 3.385 | 3.386 | 99,97 % | 0 | 1 | 1 | 0 | 0 | 1 | 3.385 | 1 |

*flach* = `open == high == low == close`. *verworfen* = Aggregate aus weniger
als der Hälfte der erwarteten Minutenbars. *nutzbar* = Summe der Segmente, die
lang genug für Warmup plus eine ganze Episode sind.

## Befund

**Keine OHLC-Verletzungen, keine Duplikate, keine nicht-positiven Preise** auf
allen Timeframes. Die Qualität der Binance-Archive ist durchgehend hoch.

**Alle größeren Lücken liegen 2017–2018**, in der Frühzeit der Börse
(Wartungsfenster). Beispiele auf H1:

```
2017-09-06 15:00 -> 23:00   7 Bars
2018-02-07 23:00 -> 02-09 10:00  34 Bars
2018-06-26 01:00 -> 12:00  10 Bars
```

Diese Lücken erzeugen Segmentgrenzen. Dadurch hat H1 neun Segmente; ab 2019
ist die Reihe praktisch lückenlos.

**Der Unterschied zwischen `Bars` und `nutzbar`** kommt nicht von schlechten
Daten, sondern von der Mindestsegmentlänge: auf M5 verlangt eine Episode von
90 Tagen 25.920 Bars plus 128 Warmup. Segmente, die kürzer sind, können keine
vollständige Episode tragen und werden für das Sampling nicht verwendet.
Auf M5 fallen dadurch 218.000 Bars aus den Frühjahren weg.

**Die 857 flachen Bars auf M5** (0,09 %) sind Minuten ohne Handel, überwiegend
2017/2018. Auf H1 sind es zwei. Sie werden nicht entfernt, aber ihre ATR ist
0 — die Feature-Pipeline erzeugt dort NaN statt einer Division durch Null, und
diese Bars fallen aus dem gültigen Bereich.

**Return-Ausreißer:** null auf allen TFs beim Schwellwert 15·ATR. Die großen
BTC-Crashes (März 2020, Mai 2021, FTX) liegen alle darunter und bleiben
erhalten — das ist gewollt, siehe `LEAKAGE_FINDINGS.md`, Punkt 6.

## Einschränkung, die bestehen bleibt

Diese Daten sind **nicht** die, auf denen gehandelt wird:

| | Binance Spot | Broker-CFD (Tickmill/FTMO) |
|---|---|---|
| Spread | im Orderbuch, nicht in den Bars | broker-spezifisch, je Bar unterschiedlich |
| Handelszeiten | 24/7 ohne Unterbrechung | Wartungsfenster, teils Wochenendpausen |
| Preisniveau | Spot-Referenz | Broker-Feed mit eigenem Aufschlag |
| Volumen | echtes Handelsvolumen | Tick-Volumen (Anzahl Kursänderungen) |

Der letzte Punkt trifft das Feature `volume_z` direkt: MT5 liefert für CFDs
`tick_volume`, nicht das gehandelte Volumen. Die Verteilung unterscheidet sich.
Ein auf Binance-Volumen trainiertes Modell sieht live eine andere Größe.

**Konsequenz:** Die Walk-Forward-Validierung in P5 muss auf MT5-Broker-Daten
wiederholt werden, bevor ein Modell live geht. Bis dahin gelten die
Ergebnisse als Machbarkeitsnachweis der Pipeline, nicht als Aussage über die
Strategie.
