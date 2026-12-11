# Vorregistrierung: Seed-Ensemble gegen Seed-Auswahl

Festgelegt VOR dem Lauf. Datum: 2026-12-11.

## Aufbau

Ein Trainingslauf, H1, 12 Folds, Seeds 42/1337/2024, 60.000 Schritte,
reward pnl, Profil tickmill_relativ, 20 Merkmale, min_holding 6h,
gamma auto (0,99702), min_delta 0,0.

Beide Vergleichszahlen kommen aus DEMSELBEN Training, gepaart je Fold:

* `agent`          = Seed mit der hoechsten Validierungs-Sharpe (bisherige Methode)
* `agent_ensemble` = mean_prob ueber alle drei Seeds (keine Auswahl)

Damit gibt es keinen Confound aus unterschiedlichem Training.

## Was ich erwarte, und was nicht

Zwei Effekte wirken GEGENEINANDER:

1. Die Auswahl nach Validierung ist nicht wertlos: innerhalb einer
   Konfiguration ist r = +0,255. Sie trifft also im Schnitt einen etwas
   besseren Seed als den Durchschnitt.
2. Ein Ensemble gewinnt durch Kombination und kann besser sein als jeder
   einzelne Seed.

Welcher Effekt groesser ist, sage ich NICHT vorher. Die Richtung des
Medians ist offen.

Was ich vorhersage, weil es direkt aus `expected_variance_reduction`
folgt: die STREUUNG der Fold-Sharpe faellt. Bei 50 % gemeinsamer Varianz
und k=3 ist der erwartete Faktor 0,816.

## Vorregistrierte Kennzahlen

* primaer:   Median der Test-Sharpe ueber 12 Folds, Ensemble gegen Auswahl
* sekundaer: Standardabweichung der Test-Sharpe ueber 12 Folds
* Vorzeichentest, gepaart ueber die 12 Folds

## Erfolgskriterium

Das Ensemble gilt als Verbesserung, wenn BEIDE zutreffen:

* der Median ist nicht niedriger als bei der Auswahl, UND
* die Streuung ist niedriger.

Ein hoeherer Median allein genuegt nicht: bei 12 Folds und SE 2,01 je
Fenster ist der SE des Medians 0,58, ein Unterschied unter 1,2 ist also
nicht von Rauschen zu unterscheiden.

## Was dieser Lauf NICHT behebt

Jedes einzelne Modell waehlt seinen Checkpoint weiter ueber das
Validierungsfenster. Diese Auswahl bleibt r = +0,255 unterworfen. Das
Ensemble entschaerft nur die Auswahl ZWISCHEN Seeds.

Ausserdem: die frueheren 1-Seed-Laeufe hatten gar keine Seed-Auswahl.
Das Ensemble ist also ein NEUER Hebel, nicht die Behebung eines Fehlers
in den Zahlen, auf denen meine bisherigen Schluesse beruhen.
