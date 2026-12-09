# Kostenprofile

Vier Profile unter `config/costs/`. Jeder Wert ist einzeln gekennzeichnet:

| Marke | Bedeutung |
|---|---|
| `[official]` | von der Anbieterseite oder einem Pflichtdokument, Quelle in der Datei |
| `[unverified]` | nur aus Drittquellen, nicht am Original geprüft |
| `[assumption]` | von mir gesetzt, weil keine Quelle zu finden war |

Diese Trennung ist der Zweck des Dokuments. Ein Backtest mit erfundenen
Kosten sieht genauso aus wie einer mit echten; der Unterschied zeigt sich
erst im Livebetrieb. Recherchestand aller Werte: 9. Dezember 2026.

## Übersicht

| | Tickmill | FTMO | Binance Futures | Coinbase |
|---|---|---|---|---|
| Typ | CFD (MT5) | CFD (MT5, Prop) | Perpetual | Spot |
| Spread typisch | 24,90 USD `[official]` | 30 USD `[assumption]` | 1 USD `[assumption]` | 1 USD `[assumption]` |
| Spread Minimum | 12 USD `[official]` | 10 USD `[assumption]` | 0,10 USD | 0,01 USD |
| Kommission je Seite | 0 `[official]` | 0,0325 % `[official]` | 0,05 % `[unverified]` | 0,60 % `[unverified]` |
| Slippage je Seite | 5 USD `[assumption]` | 5 USD `[assumption]` | 2 USD `[assumption]` | 5 USD `[assumption]` |
| Haltekosten | 10 % p. a., 5 Freitage `[official]` | 10 % p. a. `[unverified]` | Funding 0,01 % / 8 h `[unverified]` | keine |
| Mindest-Lot | 0,01 | 0,01 | 0,001 | 0,0001 |
| Hebel | 200 | 30 `[unverified]` | 20 | 1 |

## Was belegt ist und was nicht

**Tickmill** ist das belastbarste Profil. Spread, Mindestspread, Kommission,
Kontraktgröße, Lot-Schritte und Hebel stehen auf der Instrumentenseite oder
im CySEC-Basisinformationsblatt. Die 5 swapfreien Tage für Krypto-Longs und
die 10 % p. a. danach stehen dort ebenfalls. Nicht belegt sind Slippage
(nirgends publiziert) und die maximale Lotgröße (Seite nennt 30, eine
Drittquelle 10 — konservativ 10 gesetzt).

**FTMO** publiziert keine Spread-Werte für BTCUSD. Reviews nennen 1 bis 59
USD; ich habe 30 als konservative Mitte gesetzt. Belegt sind die Kommission
(0,0325 % je Seite) und die Begrenzung auf 5 Lots pro Trade. Die Swap-Sätze
habe ich nicht gefunden und als Platzhalter von Tickmill übernommen.

Die Wochenendregel ist widersprüchlich: die Mehrzahl der Quellen sagt, auf
dem Standardkonto sei Halten über das Wochenende untersagt, auf dem
Swing-Konto erlaubt. Das Profil steht auf `weekend_holding_allowed: true`,
weil du für Krypto-CFD gegen Wochenend-Flat entschieden hast. Wer FTMO
Standard handelt, setzt `env.limits.force_flat_before_weekend` auf `true` —
das verändert das gelernte Verhalten deutlich und verlangt ein neues
Training.

**Binance Futures** und **Coinbase** sind Referenzprofile, kein MT5. Die
offiziellen Gebührenseiten sind von hier aus nicht erreichbar; alle Werte
stammen aus Drittquellen. Bei Coinbase widersprechen sich die Angaben zur
untersten Volumenstufe (0,40/0,60, 0,50/0,90, 0,60/1,20 Prozent) — gewählt
ist der konservativste Wert. Diese Profile dienen dem Vergleich: sie zeigen,
wie stark das Ergebnis am Kostenmodell hängt, nicht wie dort zu handeln wäre.

## Wie die Kosten wirken

* **Spread**: eine Seite zahlt den halben Spread, ein Round-Trip den ganzen.
  Bei Tickmill sind das 24,90 USD je 1 BTC, also 2,49 USD je Round-Trip bei
  0,10 Lot. Ein Agent mit 200 Trades je Testfenster zahlt damit etwa 498 USD
  — bei 0,10 BTC Position und 50.000 USD Kurs rund 10 Prozent des
  eingesetzten Nominals.
* **Stressaufschlag**: weitet den Spread, wenn der Betrag des Log-Returns
  einer Bar `stress_return_atr`-fach über dem ATR liegt. Bei Tickmill Faktor
  3. Das modelliert, dass sich der Spread genau dann weitet, wenn ein Modell
  handeln will.
* **Swap** bei Tickmill: Krypto-Longs sind die ersten 5 Haltetage frei,
  danach 10 % p. a. Das hast du so gewünscht, mit einem Vorbehalt, der hier
  stehen bleibt: ein Agent kann lernen, Positionen vor Tag 6 zu schließen —
  eine Tickmill-Eigenheit, die bei FTMO oder Binance nicht existiert. Ein so
  trainiertes Modell ist nicht portabel.
* **Funding** bei Binance statt Swap: 0,01 % je 8 Stunden, dreimal täglich.
  Positives Funding zahlt der Long.

## Vor dem Livebetrieb

Die einzige verbindliche Quelle ist das eigene MT5-Terminal. `SymbolInfo`
liefert Kontraktgröße, Lot-Schritte, Mindest-Lot, aktuellen Spread und die
Swap-Sätze des Kontos. Diese Werte gehören in das Profil, bevor ein
Walk-Forward als Entscheidungsgrundlage taugt.

`scripts/08_spread_sensitivity.py` prüft die Gegenrichtung: ob ein Vorteil
auch bei doppeltem oder dreifachem Spread hält. Ein Ergebnis, das nur bei
exakt 24,90 USD besteht, hängt an einer Annahme und nicht am Modell.
