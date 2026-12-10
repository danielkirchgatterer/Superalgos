"""Regimefilter als Risikobudget ueber einem gelernten Modell.

Die Messungen in ``docs/RESULTS.md`` lassen zwei Dinge nebeneinander stehen:

* Der gelernte Klassifikator traegt eine Richtung, die nach Kosten knapp
  ueber null liegt (Median +1,45 Sharpe ueber 24 Folds, Latte +1,97).
* Der regelbasierte Long/Flat-Filter hebt den Sharpe nicht, senkt den
  Maximalverlust aber in 19 von 21 Fenster/TF-Kombinationen.

Das sind verschiedene Groessen: das Modell entscheidet die RICHTUNG, der
Filter das RISIKOBUDGET. Dieses Modul legt das eine ueber das andere statt
sie gegeneinander zu stellen.

WARUM DAS AUF AKTIONSFOLGEN RECHNET, NICHT IM ENVIRONMENT

``ClassifierPolicy`` liest nur die letzte Feature-Zeile der Beobachtung. Ihre
Aktion auf Bar ``i`` haengt damit ausschliesslich von ``features[i]`` ab, nicht
von Position, Haltedauer oder Drawdown. Deshalb laesst sich die Aktionsfolge
vorab berechnen und danach mit dem Regime verrechnen -- das Ergebnis ist
identisch zu einem Durchlauf im Environment, und ``tests/test_overlay.py``
prueft genau diese Gleichheit.

Fuer PPO gilt das NICHT: dessen Beobachtung enthaelt den Zustand, seine
Aktionsfolge haengt also davon ab, was das Overlay vorher getan hat. Ein
Overlay ueber PPO braucht einen Eingriff im Environment, nicht hier.

DIE VORREGISTRIERTE REGEL

``combine_agreement``: eine Position nur, wenn Modell und Regime in dieselbe
Richtung zeigen, sonst flat. Das ist nicht gewaehlt, sondern folgt aus der
Rollenverteilung -- der Filter ist ein Budget, und ein Budget kann Risiko nur
wegnehmen, nie hinzufuegen. Die beiden anderen Regeln sind zum Vergleich da,
nicht zur Auswahl.
"""
from __future__ import annotations

import numpy as np

#: Aktionen des Environments.
SHORT, FLAT, LONG = 0, 1, 2


def classifier_actions(model, features: np.ndarray, *,
                       threshold: float = 0.0,
                       valid: np.ndarray | None = None) -> np.ndarray:
    """Aktion je Bar, allein aus der Feature-Zeile dieser Bar.

    Spiegelt ``supervised.ClassifierPolicy.predict``: ueber
    ``0.5 + threshold`` long, unter ``0.5 - threshold`` short, dazwischen
    flat; eine Zeile mit nicht endlichen Werten ergibt flat.

    ``features`` ist ``(T, F)`` und muss mit demselben Scaler skaliert sein,
    mit dem das Modell gefittet wurde -- also ``dataset.features``.
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"features muss (T, F) sein, nicht {x.shape}")
    out = np.full(len(x), FLAT, dtype=np.int64)
    endlich = np.isfinite(x).all(axis=1)
    if valid is not None:
        endlich &= np.asarray(valid, dtype=bool)
    if not endlich.any():
        return out
    p = np.asarray(model.predict_proba(x[endlich]), dtype=np.float64)[:, 1]
    teil = np.full(len(p), FLAT, dtype=np.int64)
    teil[p > 0.5 + threshold] = LONG
    teil[p < 0.5 - threshold] = SHORT
    out[endlich] = teil
    return out


def regime_direction(close: np.ndarray, window_bars: int) -> np.ndarray:
    """Richtung des langsamen Regimes: LONG ueber dem SMA, SHORT darunter.

    Anders als ``regime_actions`` im Filterskript ist das ein RICHTUNGS-
    signal, kein Handelssignal: unter dem SMA steht hier SHORT, nicht FLAT.
    Erst die Kombinationsregel entscheidet, ob daraus eine Position wird.

    Solange das Fenster nicht voll ist, steht FLAT -- ein halb gefuellter
    Durchschnitt ist keine Entscheidungsgrundlage, und FLAT stimmt mit keiner
    Richtung ueberein, haelt das Overlay also aus dem Markt.
    """
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, FLAT, dtype=np.int64)
    if window_bars <= 0 or n < window_bars:
        return out
    kum = np.concatenate(([0.0], np.cumsum(c)))
    sma = (kum[window_bars:] - kum[:-window_bars]) / window_bars
    out[window_bars - 1:] = np.where(c[window_bars - 1:] > sma, LONG, SHORT)
    return out


def combine_agreement(model_actions: np.ndarray,
                      regime: np.ndarray) -> np.ndarray:
    """VORREGISTRIERT: Position nur bei Uebereinstimmung, sonst flat.

    Das Modell darf die Richtung bestimmen, das Regime darf sie verweigern.
    Risiko kann dabei nur wegfallen, nie entstehen: die Zahl der Bars im
    Markt ist nie groesser als beim Modell allein.
    """
    m = np.asarray(model_actions, dtype=np.int64)
    r = np.asarray(regime, dtype=np.int64)
    _pruefe(m, r)
    return np.where((m == r) & (m != FLAT), m, FLAT).astype(np.int64)


def combine_veto_long(model_actions: np.ndarray,
                      regime: np.ndarray) -> np.ndarray:
    """Zum Vergleich: nur Longs brauchen die Zustimmung des Regimes.

    Begruendung des Gegenstuecks: BTC hat historisch eine starke Aufwaerts-
    drift, Shorts sind die seltenere und teurere Wette. Wer nur Longs filtert,
    laesst dem Modell seine Shorts. Nicht vorregistriert.
    """
    m = np.asarray(model_actions, dtype=np.int64)
    r = np.asarray(regime, dtype=np.int64)
    _pruefe(m, r)
    out = m.copy()
    out[(m == LONG) & (r != LONG)] = FLAT
    return out


def combine_model_only(model_actions: np.ndarray,
                       regime: np.ndarray) -> np.ndarray:
    """Zum Vergleich: das Regime wird ignoriert. Das ist die Messlatte."""
    m = np.asarray(model_actions, dtype=np.int64)
    _pruefe(m, np.asarray(regime, dtype=np.int64))
    return m.copy()


COMBINERS = {
    "agreement": combine_agreement,
    "veto_long": combine_veto_long,
    "model_only": combine_model_only,
}
#: Die Regel, die vorab festgelegt wurde. Die anderen sind Vergleich.
PREREGISTERED = "agreement"


def _pruefe(m: np.ndarray, r: np.ndarray) -> None:
    if m.shape != r.shape:
        raise ValueError(f"Formen passen nicht: {m.shape} und {r.shape}")
    for name, a in (("model_actions", m), ("regime", r)):
        if not np.isin(a, (SHORT, FLAT, LONG)).all():
            raise ValueError(f"{name} darf nur 0, 1 oder 2 enthalten")


def exposure(actions: np.ndarray) -> float:
    """Anteil der Bars mit offener Position."""
    a = np.asarray(actions)
    return float(np.mean(a != FLAT)) if len(a) else 0.0
