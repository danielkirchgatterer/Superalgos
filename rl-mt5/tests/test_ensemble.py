"""Tests fuer das Seed-Ensemble."""

from __future__ import annotations

import numpy as np
import pytest

from rlmt5.ensemble import (
    FLAT,
    LONG,
    SHORT,
    EnsemblePolicy,
    expected_variance_reduction,
    load_ensemble,
)


class FakeModel:
    """Minimales Modell: feste Wahrscheinlichkeiten, Schnittstelle wie SB3."""

    def __init__(self, probs):
        self.p = np.asarray(probs, dtype=np.float64)

    def predict(self, obs, deterministic=True):
        return np.array(int(np.argmax(self.p))), None


def _mit_fakes(monkeypatch, policy):
    """Ersetzt die SB3-Wahrscheinlichkeitsabfrage durch die der FakeModels."""
    monkeypatch.setattr(EnsemblePolicy, "_probs",
                        staticmethod(lambda model, obs: model.p))
    return policy


# -- Aufbau -----------------------------------------------------------------

def test_leeres_ensemble_wird_abgelehnt():
    with pytest.raises(ValueError, match="mindestens ein Modell"):
        EnsemblePolicy([])


def test_unbekannter_modus_wird_abgelehnt():
    with pytest.raises(ValueError, match="erlaubt sind"):
        EnsemblePolicy([FakeModel([1, 0, 0])], mode="median")


def test_laenge_ist_zahl_der_modelle():
    e = EnsemblePolicy([FakeModel([1, 0, 0]), FakeModel([0, 1, 0])])
    assert len(e) == 2


def test_load_ensemble_ohne_pfade():
    with pytest.raises(ValueError, match="keine Modellpfade"):
        load_ensemble([None, ""])


# -- Ein Modell ist identisch mit sich selbst -------------------------------

@pytest.mark.parametrize("modus", ["mean_prob", "vote"])
@pytest.mark.parametrize("p", [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.6, 0.2]])
def test_ensemble_aus_einem_modell_ist_das_modell(monkeypatch, modus, p):
    """Entscheidender Test: ein Ensemble aus k=1 darf nichts veraendern.

    Damit ist belegt, dass der Ensemble-Pfad dieselbe Entscheidung faellt
    wie das Modell allein - ein Unterschied in der Messung kann also nicht
    vom Wrapper kommen.
    """
    m = FakeModel(p)
    e = _mit_fakes(monkeypatch, EnsemblePolicy([m], mode=modus))
    a_ens, _ = e.predict(np.zeros(4), deterministic=True)
    a_mod, _ = m.predict(np.zeros(4), deterministic=True)
    assert int(a_ens) == int(a_mod)


def test_probabilities_bei_einem_modell_unveraendert(monkeypatch):
    m = FakeModel([0.5, 0.3, 0.2])
    e = _mit_fakes(monkeypatch, EnsemblePolicy([m]))
    assert np.allclose(e.probabilities(np.zeros(4)), [0.5, 0.3, 0.2])


# -- mean_prob --------------------------------------------------------------

def test_mean_prob_mittelt(monkeypatch):
    e = _mit_fakes(monkeypatch, EnsemblePolicy(
        [FakeModel([1.0, 0.0, 0.0]), FakeModel([0.0, 0.0, 1.0])]))
    assert np.allclose(e.probabilities(np.zeros(4)), [0.5, 0.0, 0.5])


def test_mean_prob_schlaegt_knappe_mehrheit(monkeypatch):
    """Zwei knappe SHORT gegen ein sehr sicheres LONG.

    Der Mehrheitsentscheid waehlt SHORT, die gemittelte Wahrscheinlichkeit
    LONG. Das ist der inhaltliche Unterschied der beiden Modi.
    """
    modelle = [FakeModel([0.40, 0.35, 0.25]),
               FakeModel([0.40, 0.35, 0.25]),
               FakeModel([0.02, 0.03, 0.95])]
    e_mean = _mit_fakes(monkeypatch, EnsemblePolicy(modelle, mode="mean_prob"))
    e_vote = _mit_fakes(monkeypatch, EnsemblePolicy(modelle, mode="vote"))
    assert int(e_mean.predict(np.zeros(4))[0]) == LONG
    assert int(e_vote.predict(np.zeros(4))[0]) == SHORT


def test_mean_prob_ist_deterministisch(monkeypatch):
    e = _mit_fakes(monkeypatch, EnsemblePolicy(
        [FakeModel([0.3, 0.4, 0.3]), FakeModel([0.3, 0.5, 0.2])]))
    werte = {int(e.predict(np.zeros(4), deterministic=True)[0]) for _ in range(20)}
    assert werte == {FLAT}


# -- vote -------------------------------------------------------------------

def test_vote_mehrheit(monkeypatch):
    e = _mit_fakes(monkeypatch, EnsemblePolicy(
        [FakeModel([1, 0, 0]), FakeModel([1, 0, 0]), FakeModel([0, 0, 1])],
        mode="vote"))
    assert int(e.predict(np.zeros(4))[0]) == SHORT


def test_vote_gleichstand_wird_flat(monkeypatch):
    """Bei Gleichstand FLAT: keine Kosten, kein Risiko."""
    e = _mit_fakes(monkeypatch, EnsemblePolicy(
        [FakeModel([1, 0, 0]), FakeModel([0, 0, 1])], mode="vote"))
    assert int(e.predict(np.zeros(4))[0]) == FLAT


def test_vote_dreifacher_gleichstand_wird_flat(monkeypatch):
    e = _mit_fakes(monkeypatch, EnsemblePolicy(
        [FakeModel([1, 0, 0]), FakeModel([0, 1, 0]), FakeModel([0, 0, 1])],
        mode="vote"))
    assert int(e.predict(np.zeros(4))[0]) == FLAT


# -- Form der Wahrscheinlichkeiten -----------------------------------------

def test_falsche_zahl_von_aktionen_wird_erkannt():
    class Zweiarmig:
        def predict(self, obs, deterministic=True):
            return np.array(0), None

        class policy:  # noqa: N801
            @staticmethod
            def obs_to_tensor(obs):
                return obs, None

            @staticmethod
            def get_distribution(t):
                class D:
                    class distribution:
                        class probs:
                            @staticmethod
                            def cpu():
                                class C:
                                    @staticmethod
                                    def numpy():
                                        return np.array([[0.5, 0.5]])
                                return C()
                return D()

    e = EnsemblePolicy([Zweiarmig()])
    with pytest.raises(ValueError, match="Aktionswahrscheinlichkeiten"):
        e.probabilities(np.zeros(4))


# -- Streuungsreduktion ----------------------------------------------------

def test_streuungsreduktion_k1_ist_eins():
    for anteil in (0.0, 0.5, 1.0):
        assert expected_variance_reduction(1, anteil) == pytest.approx(1.0)


def test_streuungsreduktion_faellt_mit_k():
    werte = [expected_variance_reduction(k, 0.5) for k in (1, 2, 3, 5, 10)]
    assert werte == sorted(werte, reverse=True)


def test_streuungsreduktion_ohne_gemeinsame_varianz_ist_wurzel_k():
    assert expected_variance_reduction(4, 0.0) == pytest.approx(0.5)


def test_streuungsreduktion_voll_gemeinsam_bringt_nichts():
    assert expected_variance_reduction(10, 1.0) == pytest.approx(1.0)


def test_streuungsreduktion_prueft_argumente():
    with pytest.raises(ValueError, match="k muss"):
        expected_variance_reduction(0, 0.5)
    with pytest.raises(ValueError, match="shared_fraction"):
        expected_variance_reduction(3, 1.5)


# -- Echter SB3-Pfad --------------------------------------------------------

def test_echte_sb3_wahrscheinlichkeiten(tmp_path):
    """Belegt, dass ``_probs`` gegen die echte SB3-API funktioniert.

    Die uebrigen Tests ersetzen ``_probs`` durch die FakeModels; dieser
    Test prueft die Stelle, an der sich die SB3-Schnittstelle aendern
    koennte: ``policy.obs_to_tensor`` und
    ``get_distribution(...).distribution.probs``.
    """
    gym = pytest.importorskip("gymnasium")
    sb3 = pytest.importorskip("stable_baselines3")

    class Dummy(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (4,), dtype=np.float32)
        action_space = gym.spaces.Discrete(3)

        def reset(self, seed=None, options=None):
            return np.zeros(4, dtype=np.float32), {}

        def step(self, a):
            return np.zeros(4, dtype=np.float32), 0.0, False, True, {}

    m = sb3.PPO("MlpPolicy", Dummy(), n_steps=64, batch_size=32,
                seed=1, device="cpu", verbose=0)
    obs = np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32)

    p = EnsemblePolicy._probs(m, obs)
    assert p.shape == (3,)
    assert p.sum() == pytest.approx(1.0, abs=1e-6)
    assert (p >= 0).all()

    # k=1 muss die Entscheidung des Modells exakt reproduzieren.
    e = EnsemblePolicy([m])
    assert int(e.predict(obs, deterministic=True)[0]) == int(
        m.predict(obs, deterministic=True)[0])


# -- Config-Defaults, die auf Messungen beruhen -----------------------------

def test_min_delta_default_ist_null():
    """Default 0.0, weil eine 1-SE-Huerde echtes Signal wegwirft (r=+0,255)."""
    from rlmt5.config import Config
    c = Config.load("config/config.yaml")
    assert c.training.early_stopping.min_delta == 0.0


def test_min_delta_auto_bleibt_moeglich():
    from rlmt5.config import EarlyStoppingCfg
    assert EarlyStoppingCfg(min_delta="auto").min_delta == "auto"


def test_ensemble_mode_default_ist_mean_prob():
    from rlmt5.config import Config
    c = Config.load("config/config.yaml")
    assert c.evaluation.ensemble_mode == "mean_prob"
