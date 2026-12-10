---
name: insider-cluster-scan
description: Scannt SEC-Form-4-Insiderkäufe auf Cluster-Käufe, prüft Optionsliquidität und schätzt die Erfolgswahrscheinlichkeit eines Calls/Puts. Verwenden bei "Insider-Scan", "Cluster-Käufe" oder täglichem Report.
---

# Insider-Cluster-Scan

Parameter (falls nicht angegeben): Zeitraum 14 Tage, Top 5, Haltedauer 60-90 Tage, Risikobudget 500 EUR.

## Ablauf
1. Form-4-Käufe der letzten N Tage über den SEC-Insider-Connector holen.
2. Nur Open-Market-Käufe (Code P). Ausschließen: Optionsausübungen, Awards, Geschenke, Verkäufe, 10b5-1-Pläne.
3. Pro Ticker gruppieren: Anzahl unabhängiger Insider, Rollen, Kaufwert gesamt und je Person, Bestandsplus in %, Datum erster/letzter Kauf.
4. Cluster = mindestens 3 unabhängige Insider innerhalb von 30 Tagen UND (Kaufwert > 100.000 USD ODER Bestandsplus > 10 %).
5. Für jeden Cluster über Alpha Vantage: Kurs, Kursänderung seit erstem Kauf, Marktkapitalisierung, Trend, Earnings-Termin.
6. Optionskette (60-120 Tage Restlaufzeit) holen. Gate: Spread > 10 % der Prämie oder Open Interest < 100 = "nicht handelbar".
7. Für handelbare Kandidaten: Breakeven, nötige Bewegung in %, Max-Verlust, Theta, Bull-Call-Spread vs. Long Call.
8. Wahrscheinlichkeit herleiten: Basisrate nach Größenklasse aus Studien, Anpassungen in Prozentpunkten (Rollen, Kaufgröße, bereits erfolgter Kursanstieg, Trend, Earnings, Liquidität), Endwert mit Spanne und Konfidenz, Erwartungswert. Negativer Erwartungswert = "Kein Trade".
9. Historische Gegenprobe: Kursentwicklung 5/21/90 Tage nach früheren Clustern desselben Tickers, falls Daten vorliegen.

## Regeln
- Keine erfundenen Zahlen. Fehlende Daten klar nennen.
- Trenne [FAKT mit Quelle], [ANNAHME], [SCHÄTZUNG].
- Aktien-Überrendite ist nicht Options-Gewinn. Immer über den Breakeven rechnen.
- Form-4-Meldeverzögerung bis 2 Geschäftstage beachten.
- Keine Anlageberatung. Wahrscheinlichkeit ist eine Modellschätzung.

## Ausgabe (Deutsch, als Markdown-Datei reports/insider-YYYY-MM-DD.md)
1. Ranking-Tabelle: Ticker | Insider | Kaufwert | Marktkap. | Kurs seit Kauf | Handelbar? | Wahrscheinlichkeit | Empfehlung
2. Je Top-Kandidat: Trade-Vorschlag (Strikes, Laufzeit, Prämie, Breakeven, Max-Verlust, Positionsgröße), Szenarien Bull/Basis/Bear, drei Gegenargumente, Ausstiegsregeln.
3. Ausgeschlossene Kandidaten mit Grund.
4. Quellen, Zeitstempel und fehlende Daten.
