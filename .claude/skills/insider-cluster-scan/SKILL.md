---
name: insider-cluster-scan
description: Scannt SEC-Form-4-Insiderkäufe auf Cluster-Käufe, prüft Optionsliquidität und schätzt die Erfolgswahrscheinlichkeit eines Calls/Puts. Verwenden bei "Insider-Scan", "Cluster-Käufe" oder täglichem Report.
---

# Insider-Cluster-Scan

Parameter (falls nicht angegeben): Zeitraum 14 Tage, Top 5, Haltedauer 60-90 Tage, Risikobudget 500 EUR.

## Datenquellen (geprüft 2026-12-10)

MCP-Server `beatandraise` (SEC EDGAR, Stand-Snapshot, kein Ratelimit bekannt):
- `query_sec` — SQL/DuckDB über viele Firmen. Tabelle `filing_entities`
  (accession_number, cik, name, `role` = issuer | reporting_owner, form, filing_date)
  und `companies` (cik, name, sic, sic_description, tickers[], exchanges[]).
  Enthält **nur Filing-Metadaten**, keine Transaktionszeilen.
- `get_insider_transactions(cik, from_date, to_date, limit, include_footnotes)` —
  geparste Form-4-Zeilen pro Firma: Owner (Name, Titel, Relationship),
  Transaktionscode, Datum, Stück, Preis, Bestand danach, Feld `plan_10b5_1`,
  Amendments (Form 4/A) inkl. `amends_accession` / `amended_by`.
  Codes: P=Purchase, S=Sale, A=Award, M=Exercise, G=Gift, F=Tax-Withholding.
- `get_fiscal_calendar(cik)` — Fiskalkalender, gemeldete Quartale.
- `verify_figure` / `verify_quote` / `check_citations` — Zahlen gegen das Filing prüfen.

MCP-Server `alphavantage` (**Free-Tier-Key: 25 Requests/Tag, 1 Request/Sekunde**):
- Frei nutzbar: `GLOBAL_QUOTE`, `TIME_SERIES_DAILY_ADJUSTED`, `COMPANY_OVERVIEW`,
  `EARNINGS_CALENDAR`, `SYMBOL_SEARCH`, `INSIDER_TRANSACTIONS`, `NEWS_SENTIMENT`.
- **Premium, mit diesem Key NICHT verfügbar:** `REALTIME_OPTIONS`,
  `REALTIME_OPTIONS_FMV`, `HISTORICAL_OPTIONS`, `REALTIME_PUT_CALL_RATIO`,
  `REALTIME_VOLUME_OPEN_INTEREST_RATIO`.

## Ablauf

### A. Kandidaten finden (1 Call, `beatandraise.query_sec`)
Marktweit die Emittenten mit mehreren Form-4-Meldern im Fenster. `:from` = heute minus N Tage:

```sql
SELECT i.cik AS issuer_cik,
       any_value(c.name)    AS name,
       any_value(c.tickers) AS tickers,
       count(DISTINCT o.cik)                AS insider_cnt,
       count(DISTINCT i.accession_number)   AS form4_cnt,
       min(i.filing_date) AS first_filed,
       max(i.filing_date) AS last_filed
FROM filing_entities i
JOIN filing_entities o
  ON o.accession_number = i.accession_number AND o.role = 'reporting_owner'
JOIN companies c ON c.cik = i.cik
WHERE i.form = '4' AND i.role = 'issuer'
  AND i.filing_date >= :from
  AND len(c.tickers) > 0
GROUP BY i.cik
HAVING count(DISTINCT o.cik) >= 3
ORDER BY insider_cnt DESC
LIMIT 60;
```

Achtung: das ist eine **Melder**-Zählung, kein Kaufsignal. In Vesting-Monaten
(Dezember, Februar) stehen hier überwiegend Awards. Die Filterung passiert in B.

### B. Pro Kandidat die Transaktionen prüfen (`get_insider_transactions`)
Reihenfolge nach `insider_cnt` absteigend, bis genug Cluster gefunden sind.
Nur Zeilen mit **Code P** behalten. Ausschließen: M, A, G, F, S und alle Zeilen
mit `plan_10b5_1 = true`. Bei `plan_10b5_1 = null` (Filing vor 2023) als
[ANNAHME] kennzeichnen, nicht als Fakt. Form 4/A gegen das Original lesen,
damit korrigierte Zeilen nicht doppelt zählen.

Pro Ticker aggregieren: Anzahl unabhängiger Insider, Rollen, Kaufwert gesamt
und je Person, Bestandsplus in %, Datum erster/letzter Kauf.

**Cluster** = mindestens 3 unabhängige Insider mit Code-P-Käufen innerhalb von
30 Tagen UND (Kaufwert > 100.000 USD ODER Bestandsplus > 10 %).

### C. Kursbild (Alpha Vantage, Budget beachten)
Je Cluster höchstens 3 Calls: `COMPANY_OVERVIEW` (Marktkap., Sektor, Beta),
`TIME_SERIES_DAILY_ADJUSTED` (Kurs heute, Kurs am Tag des ersten Kaufs,
Trend über 50/200 Tage selbst berechnen — nicht `SMA` aufrufen, das kostet
extra Requests), `EARNINGS_CALENDAR` (nächster Termin).
Vor dem ersten Call das Request-Budget planen: 25/Tag heißt bei 3 Calls je
Kandidat maximal 8 Kandidaten pro Tag, inklusive Fehlversuchen.

### D. Optionen — Gate
`REALTIME_OPTIONS` und `HISTORICAL_OPTIONS` sind mit dem aktuellen Key premium.
Wenn die Antwort `"premium endpoint"`, `"SAMPLE DATA"` oder `"ARTIFICIAL"`
enthält, sind die gelieferten Zahlen **Beispieldaten des Anbieters, keine
Marktdaten**. Sie dürfen nicht in den Report, nicht in eine Rechnung und nicht
in eine Wahrscheinlichkeit einfließen.

In diesem Fall:
- Schritte 6 und 7 (Spread/Open-Interest-Gate, Breakeven, Theta, Spread-vs-Call)
  entfallen. Im Report unter "Handelbar?" steht `keine Optionsdaten`.
- Der Report endet bei der Aktienebene: Cluster, Kursbild, Gegenargumente.
  Keine Strikes, keine Prämien, keine Positionsgröße.
- Im Abschnitt "fehlende Daten" nennen, dass ein Alpha-Vantage-Premium-Plan
  oder eine andere Optionsquelle fehlt.

Erst wenn echte Optionsdaten vorliegen: Kette mit 60-120 Tagen Restlaufzeit,
Gate "Spread > 10 % der Prämie ODER Open Interest < 100 = nicht handelbar",
dann Breakeven, nötige Bewegung in %, Max-Verlust, Theta,
Bull-Call-Spread vs. Long Call.

### E. Wahrscheinlichkeit
Basisrate nach Größenklasse aus Studien, Anpassungen in Prozentpunkten
(Rollen, Kaufgröße, bereits erfolgter Kursanstieg, Trend, Earnings, Liquidität),
Endwert mit Spanne und Konfidenz, Erwartungswert. Negativer Erwartungswert =
"Kein Trade". Ohne Optionsdaten nur eine Aktien-Wahrscheinlichkeit nennen und
ausdrücklich als solche kennzeichnen.

### F. Historische Gegenprobe
Kursentwicklung 5/21/90 Tage nach früheren Clustern desselben Tickers. Frühere
Cluster über die SQL-Abfrage aus A mit älterem Fenster, Kurse über
`TIME_SERIES_DAILY_ADJUSTED` (ein Call deckt 20+ Jahre, also alle Termine
desselben Tickers auf einmal). Wenn das Budget nicht reicht: als fehlende
Daten ausweisen, nicht schätzen.

## Regeln
- Keine erfundenen Zahlen. Fehlende Daten klar nennen.
- Trenne [FAKT mit Quelle], [ANNAHME], [SCHÄTZUNG].
- Antworten eines Anbieters, die sich selbst als Beispiel-, Sample- oder
  Demodaten bezeichnen, sind fehlende Daten — nie als Fakt verwenden.
- Aktien-Überrendite ist nicht Options-Gewinn. Immer über den Breakeven rechnen.
- Form-4-Meldeverzögerung bis 2 Geschäftstage beachten. Zusätzlich hat der
  beatandraise-Snapshot ein `data_through`-Datum; dieses im Report nennen.
- Keine Anlageberatung. Wahrscheinlichkeit ist eine Modellschätzung.
- Ratelimit-Fehler von Alpha Vantage sind kein Nullergebnis: als fehlende
  Daten melden, nicht als "keine Kandidaten".

## Ausgabe (Deutsch, als Markdown-Datei reports/insider-YYYY-MM-DD.md)
1. Ranking-Tabelle: Ticker | Insider | Kaufwert | Marktkap. | Kurs seit Kauf | Handelbar? | Wahrscheinlichkeit | Empfehlung
2. Je Top-Kandidat: Trade-Vorschlag (Strikes, Laufzeit, Prämie, Breakeven, Max-Verlust, Positionsgröße), Szenarien Bull/Basis/Bear, drei Gegenargumente, Ausstiegsregeln.
   Ohne Optionsdaten: Punkt 2 ohne Trade-Vorschlag, nur Szenarien, Gegenargumente, Ausstiegsregeln auf Aktienebene.
3. Ausgeschlossene Kandidaten mit Grund (inkl. "nur Awards/Vesting", "10b5-1", "Melder unter Schwelle").
4. Quellen, Zeitstempel, `data_through` des SEC-Snapshots, verbrauchte Alpha-Vantage-Requests und fehlende Daten.
