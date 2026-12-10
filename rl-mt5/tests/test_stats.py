"""Die Teststatistiken selbst pruefen.

Diese Zahlen stehen in docs/RESULTS.md und entscheiden, ob ein Befund als
belegt gilt. Ein Vorzeichenfehler darin faellt nirgends auf, weil das
Ergebnis plausibel aussieht -- darum die bekannten Werte als Festpunkte.
"""
import pytest

from rlmt5.stats import binom_tail_ge, binom_tail_le, sign_test


def test_bekannte_werte_aus_den_berichten():
    """Die beiden Zahlen, auf denen der positive Befund beruht."""
    assert binom_tail_ge(18, 24) == pytest.approx(0.011327, abs=1e-6)
    assert binom_tail_ge(14, 24) == pytest.approx(0.270628, abs=1e-6)


def test_randfaelle():
    assert binom_tail_ge(0, 10) == 1.0
    assert binom_tail_ge(11, 10) == 0.0
    assert binom_tail_ge(10, 10) == pytest.approx(0.5 ** 10)
    assert binom_tail_ge(0, 0) == 1.0
    with pytest.raises(ValueError):
        binom_tail_ge(1, 5, p=1.5)


def test_die_beiden_schwaenze_ergaenzen_sich():
    """P(X >= k) + P(X <= k-1) = 1, exakt."""
    for k in range(0, 13):
        assert (binom_tail_ge(k, 12) + binom_tail_le(k - 1, 12)
                == pytest.approx(1.0, abs=1e-12))


def test_unsymmetrisches_p():
    """Bei p = 0,25 ist die Haelfte der Versuche nicht mehr der Erwartungswert."""
    assert binom_tail_ge(5, 10, p=0.25) == pytest.approx(0.078126, abs=1e-6)
    assert binom_tail_ge(5, 10, p=0.75) == pytest.approx(0.980272, abs=1e-6)


def test_vorzeichentest_schliesst_bindungen_aus():
    t = sign_test([1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 1.0, 9.0])
    assert t["n_paare"] == 4
    assert t["bindungen"] == 1
    assert t["a_besser"] == 2 and t["b_besser"] == 1
    # Drei verwertbare Paare, zwei fuer a: P(X >= 2) bei n = 3.
    assert t["p_a_besser"] == pytest.approx(0.5)


def test_vorzeichentest_ohne_verwertbare_paare():
    t = sign_test([1.0, 2.0], [1.0, 2.0])
    assert t["bindungen"] == 2
    assert t["p_a_besser"] == 1.0 and t["p_b_besser"] == 1.0
