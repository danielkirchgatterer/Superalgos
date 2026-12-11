"""Seed-Ensemble statt Seed-Auswahl.

WORAUS DAS FOLGT

Gemessen auf 294 (Validierung, Test)-Paaren aus 23 Konfigurationen
(``docs/RESULTS.md``, Abschnitt "Validierung traegt kaum Information"):

* ZWISCHEN Konfigurationen korreliert die Validierungs-Sharpe mit der
  Test-Sharpe mit r = +0,997. Das ist trivial: eine kaputte Konfiguration
  (M15 mit festen USD-Kosten) ist auf beiden Fenstern kaputt.
* INNERHALB einer Konfiguration bleibt r = +0,255, 95 %-Intervall
  [+0,14, +0,36], also 6,5 % erklaerte Varianz.

Die bisherige ``walkforward``-Logik waehlte je Fold den Seed mit der
hoechsten Validierungs-Sharpe. Bei 6,5 % erklaerter Varianz ist das
weitgehend eine Lotterie: der gewaehlte Seed gewinnt vor allem deshalb,
weil sein Validierungsfenster guenstig lag.

Ein Ensemble braucht diese Auswahl nicht. Es fasst ALLE Seeds zusammen
und kommt damit ohne Rangordnung aus - genau das, was bei r nahe null
noch funktioniert. Der idiosynkratische Teil der Streuung faellt mit
etwa 1/sqrt(k); der gemeinsame Teil bleibt.

WAS DAS NICHT LOEST

Jedes einzelne Modell waehlt seinen Checkpoint weiterhin ueber das
Validierungsfenster (Early Stopping). Diese Auswahl bleibt dem gleichen
r = +0,255 unterworfen. Das Ensemble entschaerft nur die Auswahl ZWISCHEN
den Seeds, nicht die innerhalb eines Trainingslaufs.
"""

from __future__ import annotations

import numpy as np

SHORT, FLAT, LONG = 0, 1, 2
N_AKTIONEN = 3

MODI = ("mean_prob", "vote")


class EnsemblePolicy:
    """Fasst mehrere PPO-Modelle zu einer Policy zusammen.

    Bietet genau die Schnittstelle, die ``train.evaluate_model`` braucht:
    ``predict(obs, deterministic=...) -> (aktion, None)``. Dadurch laeuft
    das Ensemble durch denselben Messpfad wie ein einzelnes Modell - es
    gibt keinen zweiten Auswertungscode, der abweichen koennte.

    ``mode="mean_prob"``: mittelt die Aktionswahrscheinlichkeiten und nimmt
    das Maximum. Nutzt die Sicherheit der einzelnen Modelle.

    ``mode="vote"``: Mehrheit der Einzelentscheidungen; bei Gleichstand
    FLAT, also die Aktion ohne Kosten und ohne Risiko.
    """

    def __init__(self, models, *, mode: str = "mean_prob") -> None:
        modelle = list(models)
        if not modelle:
            raise ValueError("EnsemblePolicy braucht mindestens ein Modell.")
        if mode not in MODI:
            raise ValueError(f"mode={mode!r}: erlaubt sind {MODI}.")
        self.models = modelle
        self.mode = mode

    def __len__(self) -> int:
        return len(self.models)

    # -- Wahrscheinlichkeiten eines einzelnen Modells ----------------------
    @staticmethod
    def _probs(model, obs) -> np.ndarray:
        """Aktionswahrscheinlichkeiten eines SB3-Modells fuer eine Beobachtung."""
        import torch

        with torch.no_grad():
            tensor, _ = model.policy.obs_to_tensor(obs)
            vert = model.policy.get_distribution(tensor)
            p = vert.distribution.probs.cpu().numpy()
        p = np.asarray(p, dtype=np.float64).reshape(-1)
        if p.size != N_AKTIONEN:
            raise ValueError(
                f"Modell liefert {p.size} Aktionswahrscheinlichkeiten, "
                f"erwartet {N_AKTIONEN}."
            )
        return p

    def probabilities(self, obs) -> np.ndarray:
        """Gemittelte Wahrscheinlichkeiten ueber alle Modelle."""
        summe = np.zeros(N_AKTIONEN, dtype=np.float64)
        for m in self.models:
            summe += self._probs(m, obs)
        return summe / float(len(self.models))

    # -- Schnittstelle fuer evaluate_model --------------------------------
    def predict(self, obs, *, deterministic: bool = True, state=None,
                episode_start=None):
        """Aktion des Ensembles. ``deterministic`` wird durchgereicht.

        Bei ``deterministic=False`` wird aus der gemittelten Verteilung
        gezogen; die Messungen laufen mit ``deterministic=True``.
        """
        if self.mode == "mean_prob":
            p = self.probabilities(obs)
            if deterministic:
                aktion = int(np.argmax(p))
            else:
                aktion = int(np.random.default_rng().choice(N_AKTIONEN, p=p / p.sum()))
            return np.array(aktion), None

        # Mehrheitsentscheid
        stimmen = np.zeros(N_AKTIONEN, dtype=np.int64)
        for m in self.models:
            a, _ = m.predict(obs, deterministic=deterministic)
            stimmen[int(np.asarray(a).reshape(-1)[0])] += 1
        hoechste = int(stimmen.max())
        gewinner = np.flatnonzero(stimmen == hoechste)
        # Gleichstand -> FLAT (keine Kosten, kein Risiko)
        aktion = FLAT if gewinner.size > 1 else int(gewinner[0])
        return np.array(aktion), None


def load_ensemble(model_paths, *, mode: str = "mean_prob", device: str = "cpu"):
    """Laedt PPO-Modelle von den Pfaden und baut ein Ensemble daraus."""
    from stable_baselines3 import PPO

    pfade = [p for p in model_paths if p]
    if not pfade:
        raise ValueError("load_ensemble: keine Modellpfade uebergeben.")
    modelle = [PPO.load(p, device=device) for p in pfade]
    return EnsemblePolicy(modelle, mode=mode)


def expected_variance_reduction(k: int, shared_fraction: float) -> float:
    """Erwartete Streuungsreduktion eines Ensembles aus ``k`` Modellen.

    ``shared_fraction`` ist der Anteil der Varianz, den alle Modelle teilen
    (gemeinsames Signal und gemeinsamer Fehler); der Rest ist
    idiosynkratisch und faellt mit 1/k.

    Rueckgabe: Faktor auf die STANDARDABWEICHUNG, also <= 1.
    """
    if k < 1:
        raise ValueError("k muss mindestens 1 sein.")
    if not 0.0 <= shared_fraction <= 1.0:
        raise ValueError("shared_fraction muss in [0,1] liegen.")
    return float(np.sqrt(shared_fraction + (1.0 - shared_fraction) / k))
