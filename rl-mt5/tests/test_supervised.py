"""Die ueberwachte Messlatte.

Sie trennt zwei Fragen, die der Walk-Forward allein nicht trennt: ob in den
Features Information steckt, und ob PPO sie findet. Damit die Antwort etwas
wert ist, muss das Ziel genau das sein, was ein Trade erreichen kann -- und
die Policy darf nichts sehen, was sie nicht sehen darf.
"""
import numpy as np
import pandas as pd
import pytest

from rlmt5.config import Config
from rlmt5.supervised import ClassifierPolicy, tradeable_target


def test_ziel_ist_das_handelbare_fenster():
    """Open(i+1) bis Open(i+1+h), nicht Close(i) bis Close(i+h).

    Das Environment entscheidet auf Close(i) und fuellt zum Open(i+1). Wer
    gegen Close-zu-Close trainiert, nimmt die Eroeffnungsluecke mit, die
    kein Trade erreicht.
    """
    df = pd.DataFrame({"open": [100.0, 101.0, 102.0, 103.0, 104.0],
                       "close": [100.5, 101.5, 102.5, 103.5, 104.5]})
    z = tradeable_target(df, horizon=1)
    assert z[0] == pytest.approx(np.log(102.0 / 101.0))
    assert z[1] == pytest.approx(np.log(103.0 / 102.0))
    # Die letzten 1+h Werte koennen nicht gebildet werden.
    assert np.isnan(z[-1]) and np.isnan(z[-2])

    z3 = tradeable_target(df, horizon=3)
    assert z3[0] == pytest.approx(np.log(104.0 / 101.0))
    assert np.isnan(z3[1:]).all()


def test_ziel_benutzt_den_schlusskurs_nicht():
    """Die Schlusskurse zu aendern darf das Ziel nicht beruehren."""
    df = pd.DataFrame({"open": [100.0, 101.0, 102.0, 103.0],
                       "close": [100.5, 101.5, 102.5, 103.5]})
    a = tradeable_target(df, 1)
    df2 = df.copy()
    df2["close"] = df2["close"] * 3.0
    b = tradeable_target(df2, 1)
    gleich = (np.isnan(a) & np.isnan(b)) | (a == b)
    assert gleich.all()


def test_policy_liest_die_juengste_feature_zeile():
    """Nicht die aelteste, nicht die Zustandswerte."""
    window, nf = 4, 3

    class Fake:
        def predict_proba(self, x):
            # Gibt den ersten Featurewert zurueck, damit sichtbar wird,
            # welche Zeile gelesen wurde.
            return np.array([[1.0 - x[0, 0], x[0, 0]]])

    p = ClassifierPolicy(model=Fake(), window=window, n_features=nf)
    # Vier Bars mit je drei Features, dann drei Zustandswerte.
    obs = np.array([0.1, 0.0, 0.0,
                    0.2, 0.0, 0.0,
                    0.3, 0.0, 0.0,
                    0.9, 0.0, 0.0,
                    1.0, 2.0, 3.0], dtype=np.float32)
    zeile = p._letzte_bar(obs)
    assert zeile == pytest.approx([0.9, 0.0, 0.0], abs=1e-6), (
        "Gelesen wurde nicht die juengste Bar. Dann handelt die Policy auf "
        "veralteten Zahlen."
    )
    aktion, _ = p.predict(obs)
    assert int(aktion) == ClassifierPolicy.LONG


def test_policy_bleibt_flach_innerhalb_der_totzone():
    class Fake:
        def __init__(self, p): self.p = p
        def predict_proba(self, x): return np.array([[1 - self.p, self.p]])

    obs = np.zeros(13, dtype=np.float32)
    for p_wert, schwelle, erwartet in (
        (0.80, 0.10, ClassifierPolicy.LONG),
        (0.52, 0.10, ClassifierPolicy.FLAT),
        (0.20, 0.10, ClassifierPolicy.SHORT),
        (0.48, 0.10, ClassifierPolicy.FLAT),
        (0.52, 0.00, ClassifierPolicy.LONG),
    ):
        pol = ClassifierPolicy(model=Fake(p_wert), window=1, n_features=10,
                               threshold=schwelle)
        aktion, _ = pol.predict(obs)
        assert int(aktion) == erwartet, (
            f"p={p_wert}, Schwelle={schwelle}: {int(aktion)} statt {erwartet}"
        )


def test_policy_bleibt_flach_bei_unbrauchbarer_beobachtung():
    """NaN im Fenster darf keinen Handel ausloesen."""
    class Fake:
        def predict_proba(self, x):
            raise AssertionError("haette nicht aufgerufen werden duerfen")

    pol = ClassifierPolicy(model=Fake(), window=1, n_features=3)
    obs = np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    aktion, _ = pol.predict(obs)
    assert int(aktion) == ClassifierPolicy.FLAT


def test_fit_schneidet_den_zielhorizont_vom_trainingsfenster_ab():
    """Die letzten Bars haben ihr Ziel ausserhalb -- sie muessen raus.

    Geprueft wird, dass fit_classifier mit einem Bereich umgehen kann, in
    dem das Ziel am Ende NaN ist, ohne diese Zeilen zu verwenden.
    """
    from rlmt5.supervised import fit_classifier

    class FakeDataset:
        n_features = 3
        def __init__(self, X): self.features = X

    rng = np.random.default_rng(5)
    n = 2000
    X = rng.standard_normal((n, 3))
    # Ziel haengt an Feature 0, damit das Modell etwas lernen kann.
    ziel = X[:, 0] * 0.01 + 0.001 * rng.standard_normal(n)
    ziel[-50:] = np.nan

    res = fit_classifier(FakeDataset(X.astype(np.float32)), ziel,
                         index_range=(0, n), kind="logreg")
    assert res.n_train == n - 50, (
        f"{res.n_train} Zeilen verwendet, erwartet {n - 50}: Zeilen ohne "
        f"Ziel duerfen nicht eingehen."
    )
    assert res.train_auc > 0.7, "Auf konstruierten Daten muss es lernen."


def test_fit_meldet_eine_einzige_klasse():
    from rlmt5.supervised import fit_classifier

    class FakeDataset:
        n_features = 2
        def __init__(self, X): self.features = X

    X = np.zeros((300, 2), dtype=np.float32)
    ziel = np.full(300, 0.01)          # immer aufwaerts
    with pytest.raises(ValueError, match="eine Klasse"):
        fit_classifier(FakeDataset(X), ziel, index_range=(0, 300))


def test_noetige_trefferquote_waechst_mit_den_kosten():
    """Die Rechnung hinter der Diagnose, als Test festgehalten.

    Noetig ist ``p > 0.5 + k / (2 * m)`` mit ``k`` den Kosten und ``m`` der
    mittleren absoluten Bewegung. Auf H1 ergibt das 58.4 Prozent bei einem
    Bar Horizont -- gemessen sind 54.1. Genau diese Luecke ist der Verlust.
    """
    def noetig(kosten_pct, bewegung_pct):
        return 0.5 + kosten_pct / (2.0 * bewegung_pct)

    # Tickmill: 34.90 USD je Round-Trip auf 1 BTC, Kurs um 47000.
    k = 34.90 / 47000.0
    assert noetig(k, 0.00437) == pytest.approx(0.585, abs=0.01)
    assert noetig(k, 0.02324) == pytest.approx(0.516, abs=0.01)
    # Haelfte der Kosten, halbe Huerde ueber 0.5.
    assert noetig(k / 2, 0.00437) - 0.5 == pytest.approx(
        (noetig(k, 0.00437) - 0.5) / 2, rel=1e-9
    )


def test_trainingsbereich_schneidet_horizont_plus_fill_ab():
    """Die Bar i zielt auf Open(i+1+h), braucht also Daten bis i+1+h.
    Abgeschnitten werden muessen 1+h Bars, nicht h."""
    from rlmt5.supervised import train_range_for_horizon
    assert train_range_for_horizon(100, 1000, 0) == (100, 999)
    assert train_range_for_horizon(100, 1000, 1) == (100, 998)
    assert train_range_for_horizon(100, 1000, 24) == (100, 975)
    assert train_range_for_horizon(100, 1000, 48) == (100, 951)


def test_trainingsbereich_wird_leer_statt_negativ():
    from rlmt5.supervised import train_range_for_horizon
    assert train_range_for_horizon(100, 110, 24) == (100, 100)
    assert train_range_for_horizon(100, 101, 0) == (100, 100)
