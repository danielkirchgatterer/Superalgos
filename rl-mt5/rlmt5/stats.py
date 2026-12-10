"""Kleine exakte Teststatistiken.

Bisher wurden die Binomialtests in den Berichten von Hand gerechnet. Das ist
die Stelle, an der sich ein Vorzeichenfehler am leichtesten einschleicht und
am schwersten auffaellt, weil das Ergebnis plausibel aussieht. Hier stehen
sie einmal, mit Tests.

Kein scipy: die Umgebung hat es nicht, und ``math.comb`` rechnet die Summe
exakt in ganzen Zahlen.
"""
from __future__ import annotations

from fractions import Fraction
from math import comb


def binom_tail_ge(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k) fuer X ~ Binomial(n, p). Exakt, dann gerundet.

    Einseitig. ``binom_tail_ge(18, 24)`` = 0,0113: die Wahrscheinlichkeit,
    unter Muenzwurf 18 oder mehr positive Folds von 24 zu sehen.
    """
    if n < 0:
        raise ValueError("n darf nicht negativ sein")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p muss in [0, 1] liegen")
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    q = Fraction(p).limit_denominator(10**9)
    summe = sum(comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(k, n + 1))
    return float(summe)


def binom_tail_le(k: int, n: int, p: float = 0.5) -> float:
    """P(X <= k). Die Gegenrichtung, fuer "schlechter als Muenzwurf"."""
    return binom_tail_ge(n - k, n, 1.0 - p)


def sign_test(a, b) -> dict:
    """Vorzeichentest auf paarweisen Differenzen a - b.

    Fuer den Vergleich zweier Lernverfahren auf **denselben** Folds. Nur
    dort gilt er: auf verschiedenen Fenstern sind die Paare keine Paare.
    Bindungen (Differenz genau 0) werden ausgeschlossen, wie ueblich.
    """
    paare = [(float(x), float(y)) for x, y in zip(a, b)]
    diff = [x - y for x, y in paare]
    plus = sum(1 for d in diff if d > 0)
    minus = sum(1 for d in diff if d < 0)
    bindungen = sum(1 for d in diff if d == 0)
    n = plus + minus
    return {
        "n_paare": len(paare),
        "a_besser": plus,
        "b_besser": minus,
        "bindungen": bindungen,
        "p_a_besser": binom_tail_ge(plus, n) if n else 1.0,
        "p_b_besser": binom_tail_ge(minus, n) if n else 1.0,
    }
