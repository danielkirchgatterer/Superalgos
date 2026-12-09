"""Ein ueberwachter Klassifikator als Policy -- die Messlatte fuer PPO.

Warum das hier steht: der Signaltest (``scripts/10_signal_check.py``) zeigt
auf H1 eine ROC-AUC von 0.561 fuer die handelbare Richtung, mit 5.9
Standardfehlern Abstand zu gemischten Labels. Es ist also Information in den
Features. Der PPO-Agent liegt im Walk-Forward trotzdem brutto bei null.

Das sind zwei verschiedene Aussagen, und sie auseinanderzuhalten entscheidet
darueber, was als naechstes zu tun ist:

  * Ist auch dieser Klassifikator nach Kosten negativ, reicht die
    Information nicht fuer den Spread. Dann hilft kein anderes
    Lernverfahren, sondern nur bessere Features, ein laengerer Timeframe
    oder niedrigere Kosten.
  * Ist er positiv und PPO nicht, schoepft PPO nicht aus, was da ist. Dann
    liegt die Arbeit beim Lernverfahren: mehr Schritte, anderes Netz,
    anderer Reward.

Gemessen wird im echten ``TradingEnv`` mit denselben Kosten, Fills und
Kennzahlen wie der RL-Agent. Eine eigene Simulation daneben waere wertlos:
beim ersten Versuch hatte ich Brutto-Returns auf 1 BTC gegen Kosten auf 0.10
Lot gerechnet und kam auf +40 Prozent in 90 Tagen.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .dataset import EnvDataset

log = logging.getLogger(__name__)


@dataclass
class ClassifierPolicy:
    """Macht aus einem Wahrscheinlichkeitsmodell eine Env-Policy.

    Der Klassifikator sieht nur die LETZTE Bar des Beobachtungsfensters --
    dieselben Zahlen, die auch der Agent dort vorfindet, bereits skaliert.
    Alles davor bleibt ungenutzt; das ist Absicht, denn die Frage ist nicht,
    wie gut ein Modell werden kann, sondern ob in den Features ueberhaupt
    etwas steckt, das nach Kosten traegt.

    ``threshold`` ist der Abstand zu 0.5, ab dem gehandelt wird. Darunter
    bleibt die Policy flach. Das ist der einzige Hebel gegen Overtrading,
    den sie hat.
    """

    model: object
    window: int
    n_features: int
    threshold: float = 0.0

    #: Aktionen des Env: 0 short, 1 flat, 2 long.
    SHORT: int = 0
    FLAT: int = 1
    LONG: int = 2

    def _letzte_bar(self, obs: np.ndarray) -> np.ndarray:
        """Die jüngste Feature-Zeile aus der Beobachtung.

        Die Beobachtung ist ``window * n_features`` Werte, aelteste Bar
        zuerst, dann die Zustandswerte (Position, Haltedauer, Drawdown).
        Gebraucht wird die letzte Feature-Zeile.
        """
        flach = np.asarray(obs, dtype=np.float64).ravel()
        ende = self.window * self.n_features
        start = ende - self.n_features
        return flach[start:ende]

    def predict(self, obs, deterministic: bool = True):
        x = self._letzte_bar(obs).reshape(1, -1)
        if not np.isfinite(x).all():
            return np.int64(self.FLAT), None
        p = float(self.model.predict_proba(x)[0, 1])
        if p > 0.5 + self.threshold:
            return np.int64(self.LONG), None
        if p < 0.5 - self.threshold:
            return np.int64(self.SHORT), None
        return np.int64(self.FLAT), None


@dataclass
class TrainResult:
    model: object
    threshold: float
    n_train: int
    train_auc: float = float("nan")
    classes: tuple = field(default_factory=tuple)


def tradeable_target(df: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    """Log-Return, den eine Entscheidung auf Bar i tatsaechlich erreicht.

    Das Environment entscheidet auf Close(i) und fuellt zum Open(i+1). Was
    danach verdient wird, ist also Open(i+1) nach Open(i+1+h) -- nicht
    Close(i) nach Close(i+h). Der Unterschied ist die Eroeffnungsluecke, und
    die ist nicht handelbar: gemessen traegt sie auch kein Signal (AUC
    0.495), waehrend das handelbare Ziel auf 0.569 kommt. Wer gegen
    Close-zu-Close trainiert, misst teilweise etwas, das der Agent nie
    bekommt.

    Rueckgabe hat die Laenge von ``df``; die letzten ``1 + horizon`` Werte
    sind NaN.
    """
    log_open = np.log(df["open"].to_numpy(dtype=np.float64))
    n = len(log_open)
    ein = np.full(n, np.nan)
    aus = np.full(n, np.nan)
    ein[: n - 1] = log_open[1:]
    if n > 1 + horizon:
        aus[: n - 1 - horizon] = log_open[1 + horizon:]
    return aus - ein


def train_range_for_horizon(start: int, end: int, horizon: int) -> tuple[int, int]:
    """Trainingsbereich, dessen Ziel nicht ins Testfenster reicht.

    ``tradeable_target`` zielt von Open(i+1) auf Open(i+1+h). Die Bar i
    braucht also Daten bis i+1+h. Bleiben die letzten ``1 + h`` Bars des
    Trainingsfensters drin, ist ihr Ziel bereits das, was danach kommt --
    Leakage, und zwar genau die Art, die ein Ergebnis unbemerkt schoen
    rechnet. Diese Funktion steht hier und nicht im Skript, damit die Regel
    nicht zwischen Aufrufern auseinanderlaeuft.

    Gibt ``(start, start)`` zurueck, wenn nach dem Abschneiden nichts bleibt.
    """
    ende = end - (1 + int(horizon))
    if ende <= start:
        return (start, start)
    return (start, ende)


def fit_classifier(
    dataset: EnvDataset,
    target: np.ndarray,
    *,
    index_range: tuple[int, int],
    threshold: float = 0.0,
    max_rows: int = 60_000,
    seed: int = 42,
    kind: str = "boosting",
) -> TrainResult:
    """Klassifikator auf den skalierten Features des Trainingsfensters.

    ``dataset`` liefert die Features bereits in der Form, die das Env dem
    Agenten zeigt (Fenster x Features, skaliert mit einem Scaler, der nur
    Trainingsdaten gesehen hat). Verwendet wird daraus nur die letzte Bar
    jedes Fensters.

    ``index_range`` ist der Bereich in Dataset-Koordinaten, auf dem gefittet
    wird. ``target`` muss in denselben Koordinaten liegen.
    """
    lo, hi = index_range
    # ``dataset.features`` ist (T, F): eine Zeile je Bar, bereits skaliert.
    # Das Beobachtungsfenster baut das Environment selbst, hier wird nur die
    # Zeile der jeweiligen Bar gebraucht.
    X = dataset.features[lo:hi].astype(np.float64)
    roh = target[lo:hi]

    m = np.isfinite(X).all(axis=1) & np.isfinite(roh)
    X, roh = X[m], roh[m]
    if len(X) > max_rows:
        X, roh = X[-max_rows:], roh[-max_rows:]
    y = (roh > 0.0).astype(np.int8)

    if len(np.unique(y)) < 2:
        raise ValueError(
            f"Nur eine Klasse im Trainingsfenster [{lo}, {hi}). "
            f"Ein Klassifikator ist darauf nicht fittbar."
        )

    if kind == "boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier
        model = HistGradientBoostingClassifier(
            max_iter=120, max_depth=4, learning_rate=0.06, random_state=seed,
        )
    elif kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=400)
    else:
        raise ValueError(f"kind={kind!r} unbekannt (boosting | logreg).")

    model.fit(X, y)

    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
    return TrainResult(
        model=model, threshold=threshold, n_train=len(X),
        train_auc=auc, classes=tuple(np.unique(y).tolist()),
    )


def evaluate_classifier(
    result: TrainResult, dataset: EnvDataset, cfg: Config, *,
    threshold: float | None = None,
):
    """Den Klassifikator als Policy durch das echte Env fahren."""
    from .train import evaluate_model
    policy = ClassifierPolicy(
        model=result.model, window=cfg.resolved.features.window,
        n_features=dataset.n_features,
        threshold=result.threshold if threshold is None else threshold,
    )
    return evaluate_model(policy, dataset, cfg)
