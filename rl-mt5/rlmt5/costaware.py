"""Kostenbewusste Schwelle: handeln nur, wo der Vorteil die Kosten deckt.

WORAUS DAS FOLGT

Die Kostenhuerde ist in ``scripts/12_breakeven.py`` hergeleitet. Ein Trade
gewinnt oder verliert im Mittel ``m`` -- die mittlere absolute Bewegung ueber
den Haltehorizont -- und kostet ``k`` je Round-Trip, beides als Anteil des
Nominals. Der Erwartungswert ``m*(2p-1) - k`` ist null bei

    p* = 0.5 + k / (2m)

Der noetige Abstand zu 0.5 ist also ``e = k / (2m)``. Das ist keine frei
gewaehlte Schwelle, sondern eine gerechnete: ``k`` kommt aus dem Kostenmodell,
``m`` aus der Volatilitaet.

WARUM JE BAR UND NICHT EINMAL

Beides schwankt. ``k`` haengt beim Profil ``tickmill`` vom Kurs ab, weil der
Spread ein fester USD-Betrag ist -- ueber den Kursbereich der Reihe um den
Faktor 15. ``m`` schwankt mit der Volatilitaet um ein Mehrfaches. Eine feste
Schwelle ist damit in ruhigen Phasen zu niedrig und in bewegten zu hoch. Die
gerechnete Schwelle verlangt in ruhigen Phasen mehr Vorteil und laesst in
bewegten mehr durch.

WAS AUF DEM TRAININGSFENSTER GEFITTET WIRD

Genau ein Skalar: wie sich die mittlere absolute Bewegung ueber ``h`` Bars zur
ATR verhaelt (``EdgeModel.atr_to_move``). Die ATR ist pro Bar und in
Preiseinheiten, gebraucht wird die Bewegung ueber ``h`` Bars als Anteil des
Kurses. Diesen Umrechnungsfaktor zu raten waere eine versteckte Wahl, also
wird er gemessen -- auf dem Trainingsfenster, mit abgeschnittenem Horizont,
wie das Ziel des Klassifikators auch.

Zur Laufzeit sieht die Schwelle auf Bar ``i`` nur ``atr[i]`` und ``close[i]``,
also nichts aus der Zukunft. ``tests/test_costaware.py`` prueft das durch
Veraenderung der Zukunft.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHORT, FLAT, LONG = 0, 1, 2


@dataclass(frozen=True)
class EdgeModel:
    """Der auf dem Trainingsfenster gemessene Zusammenhang ATR -> Bewegung.

    ``atr_to_move`` ist der Faktor, mit dem ``atr/close`` zu multiplizieren
    ist, um die erwartete absolute Bewegung ueber ``horizon`` Bars als Anteil
    des Kurses zu erhalten. Fuer eine Irrfahrt liegt er in der Groessenordnung
    von ``sqrt(horizon)``, aber gemessen wird er, nicht angenommen.
    """

    horizon: int
    atr_to_move: float
    n_train: int
    mean_atr_rel: float
    mean_move: float

    @property
    def implied_sqrt_h(self) -> float:
        """Zum Vergleich: der Faktor, den eine reine Irrfahrt ergaebe."""
        return float(self.horizon) ** 0.5


def fit_edge_model(close: np.ndarray, atr: np.ndarray, *, horizon: int,
                   index_range: tuple[int, int]) -> EdgeModel:
    """Misst ``atr_to_move`` auf einem Indexbereich.

    ``index_range`` ist das Trainingsfenster. Der Horizont wird am Ende
    abgeschnitten: die Bewegung der letzten ``horizon`` Bars liegt ausserhalb
    und waere Leakage.
    """
    if horizon < 1:
        raise ValueError(f"horizon muss >= 1 sein, nicht {horizon}")
    c = np.asarray(close, dtype=np.float64)
    a = np.asarray(atr, dtype=np.float64)
    if c.shape != a.shape:
        raise ValueError(f"close {c.shape} und atr {a.shape} passen nicht")
    start, ende = int(index_range[0]), int(index_range[1])
    ende = min(ende, len(c)) - horizon
    if ende <= start:
        raise ValueError(
            f"Trainingsfenster {index_range} ist nach Abschneiden des "
            f"Horizonts {horizon} leer")
    i = np.arange(start, ende)
    bewegung = np.abs(np.log(c[i + horizon] / c[i]))
    atr_rel = a[i] / c[i]
    gut = np.isfinite(bewegung) & np.isfinite(atr_rel) & (atr_rel > 0.0)
    if not gut.any():
        raise ValueError("keine brauchbaren Bars im Trainingsfenster")
    m_bew = float(bewegung[gut].mean())
    m_atr = float(atr_rel[gut].mean())
    return EdgeModel(horizon=horizon, atr_to_move=m_bew / m_atr,
                     n_train=int(gut.sum()), mean_atr_rel=m_atr,
                     mean_move=m_bew)


def roundtrip_cost_fraction(cost_model, close: np.ndarray, *,
                            lots: float) -> np.ndarray:
    """Round-Trip-Kosten je Bar als Anteil des Nominals.

    Ein Round-Trip ist zweimal ``transaction_cost``: oeffnen und schliessen.
    Gerechnet wird je Bar zum dortigen Kurs, nicht aus einem Durchschnitt --
    bei einem festen USD-Spread macht das den Faktor 15 aus.
    """
    c = np.asarray(close, dtype=np.float64)
    units = lots * cost_model.contract_size
    out = np.zeros(len(c), dtype=np.float64)
    for j, p in enumerate(c):
        if not np.isfinite(p) or p <= 0.0:
            out[j] = np.inf                  # unbekannter Kurs: nie handeln
            continue
        kosten = cost_model.transaction_cost(lots, float(p)).total * 2.0
        out[j] = kosten / (units * float(p))
    return out


def required_edge(cost_fraction: np.ndarray, atr: np.ndarray,
                  close: np.ndarray, model: EdgeModel) -> np.ndarray:
    """Der noetige Abstand zu 0.5 je Bar: ``e = k / (2m)``.

    Wo ``m`` nicht bestimmbar ist (ATR 0 oder nicht endlich), ist die Schwelle
    unendlich: dann wird nicht gehandelt. Lieber flach als blind.
    """
    k = np.asarray(cost_fraction, dtype=np.float64)
    a = np.asarray(atr, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    if not (k.shape == a.shape == c.shape):
        raise ValueError(f"Formen passen nicht: {k.shape}, {a.shape}, {c.shape}")
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (a / c) * model.atr_to_move
        e = k / (2.0 * m)
    e[~np.isfinite(e)] = np.inf
    e[m <= 0.0] = np.inf
    return e


def actions_from_probability(p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Long ueber ``0.5 + e``, short unter ``0.5 - e``, sonst flat."""
    pr = np.asarray(p, dtype=np.float64)
    e = np.asarray(edge, dtype=np.float64)
    if pr.shape != e.shape:
        raise ValueError(f"Formen passen nicht: {pr.shape} und {e.shape}")
    out = np.full(len(pr), FLAT, dtype=np.int64)
    gut = np.isfinite(pr) & np.isfinite(e)
    out[gut & (pr > 0.5 + e)] = LONG
    out[gut & (pr < 0.5 - e)] = SHORT
    return out


def probabilities(model, features: np.ndarray,
                  valid: np.ndarray | None = None) -> np.ndarray:
    """Wahrscheinlichkeit je Bar, 0.5 wo die Zeile unbrauchbar ist.

    0.5 heisst "kein Vorteil" und fuehrt mit jeder Schwelle zu flat.
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"features muss (T, F) sein, nicht {x.shape}")
    out = np.full(len(x), 0.5, dtype=np.float64)
    gut = np.isfinite(x).all(axis=1)
    if valid is not None:
        gut &= np.asarray(valid, dtype=bool)
    if gut.any():
        out[gut] = np.asarray(model.predict_proba(x[gut]),
                              dtype=np.float64)[:, 1]
    return out
