"""Buchfuehrung ueber getestete Varianten und Overfitting-Warnung.

Jeder Trainings- oder Auswertungslauf wird in einer JSONL-Datei vermerkt.
Der Zweck ist unbequem und absichtlich so: je mehr Varianten man probiert,
desto besser wird das beste Ergebnis, auch wenn keine davon einen Vorteil
hat. Ohne Protokoll vergisst man, wie viele es waren, und haelt den Sieger
fuer eine Entdeckung.

Die deflationierte Sharpe-Ratio (Bailey und Lopez de Prado, 2014) korrigiert
dafuer. Sie beantwortet: Wie wahrscheinlich ist es, dass die beste
beobachtete Sharpe aus ``n`` Versuchen echt ist und nicht der Gewinner einer
Lotterie? Liegt sie unter etwa 0,95, ist das Ergebnis mit der Nullhypothese
"kein Vorteil" vereinbar.
"""
from __future__ import annotations

import json
import re
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import NormalDist

EULER_MASCHERONI = 0.5772156649015329
_NORM = NormalDist()

DEFAULT_LOG = Path("artifacts") / "experiments.jsonl"


# Trennt die Foldnummer von der Notiz ab. "Fold 3 Test ..." hat kein
# Leerzeichen vor "Fold", ein Suchmuster " Fold " greift dort nicht --
# und dann zaehlt jeder Fold als eigene Variante. Genau das hat die
# Overfitting-Latte einmal von 23 auf 166 Varianten aufgeblasen.
_OHNE_FOLD = re.compile(r"\bFold\s+\d+")

@dataclass
class ExperimentEntry:
    """Ein protokollierter Lauf."""

    timestamp: str
    kind: str                     # train | walkforward | oos | benchmark
    timeframe: str
    reward_kind: str
    cost_profile: str
    fingerprint: str              # Hash der gesamten Konfiguration
    seed: int | None = None
    sharpe: float | None = None
    net_return: float | None = None
    max_drawdown: float | None = None
    n_trades: int | None = None
    n_observations: int | None = None
    note: str = ""
    # Varianten-Schluessel. Der Fingerprint deckt nur die Konfiguration ab.
    # Was ein Skript per Argument variiert -- Horizont, Entscheidungsschwelle,
    # Modellart -- steht nicht darin und wuerde sonst zu einer einzigen
    # Variante verschmelzen. Genau das setzt die Overfitting-Latte zu tief.
    # Leer gelassen zaehlt der Fingerprint.
    variant: str = ""
    hyperparams: dict = field(default_factory=dict)

    @property
    def variant_key(self) -> str:
        """Schluessel, der eine Hypothese identifiziert.

        Bevorzugt ``variant``. Fuer Eintraege, die vor dessen Einfuehrung
        geschrieben wurden, wird er aus Fingerprint und Notiz rekonstruiert:
        die Notiz nennt Horizont, Bremse und Schwelle, nur die Foldnummer
        muss weg. Ohne diese Rekonstruktion verschmelzen alte Laeufe zu einer
        Variante je Konfiguration, und die Overfitting-Latte faellt zu tief
        aus -- der Fehler, den dieses Feld verhindern soll.
        """
        if self.variant:
            return self.variant
        kopf = _OHNE_FOLD.split(self.note, maxsplit=1)[0].strip()
        return f"{self.fingerprint}|{kopf}" if kopf else self.fingerprint

    @classmethod
    def from_config(cls, cfg, *, kind: str, metrics=None, seed: int | None = None,
                    note: str = "", n_observations: int | None = None) -> "ExperimentEntry":
        hp = cfg.training.hyperparams
        return cls(
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            kind=kind,
            timeframe=cfg.timeframe,
            reward_kind=cfg.reward.kind,
            cost_profile=cfg.costs.profile,
            fingerprint=cfg.fingerprint(),
            seed=seed,
            sharpe=float(metrics.sharpe) if metrics is not None else None,
            net_return=float(metrics.net_return) if metrics is not None else None,
            max_drawdown=float(metrics.max_drawdown) if metrics is not None else None,
            n_trades=int(metrics.n_trades) if metrics is not None else None,
            n_observations=n_observations,
            note=note,
            hyperparams={
                "learning_rate": hp.learning_rate, "gamma": hp.gamma,
                "n_steps": hp.n_steps, "batch_size": hp.batch_size,
                "ent_coef": hp.ent_coef, "clip_range": hp.clip_range,
                "net_arch": list(cfg.training.net_arch),
                "window": cfg.features.window, "period_mode": cfg.features.period_mode,
            },
        )


_FOLDNR = re.compile(r"\bFold\s+(\d+)")


def dedupe_folds(entries):
    """Doppelte Messungen derselben Variante und Foldnummer entfernen.

    Ein Probelauf mit wenigen Folds und der spaetere vollstaendige Lauf
    teilen denselben Variantenschluessel. Ohne Entdoppelung zaehlen die
    ersten Folds zweimal und verschieben den Median -- einmal hat das einen
    Median von +1,45 als +1,58 ausgewiesen.

    Der spaetere Eintrag gewinnt: er stammt aus dem vollstaendigen Lauf.
    Eintraege ohne Foldnummer in der Notiz bleiben alle stehen, denn ohne sie
    ist nicht entscheidbar, ob zwei Messungen dieselbe sind.

    Gibt ``(eintraege, n_entfernt)`` zurueck.
    """
    gesehen: dict[tuple[str, str], object] = {}
    ohne_fold: list = []
    for e in entries:
        m = _FOLDNR.search(getattr(e, "note", "") or "")
        if m is None:
            ohne_fold.append(e)
        else:
            gesehen[(e.variant_key, m.group(1))] = e
    behalten = list(gesehen.values()) + ohne_fold
    return behalten, len(list(entries)) - len(behalten)


class ExperimentLog:
    """Anhaengende JSONL-Datei mit allen Laeufen."""

    def __init__(self, path: str | Path = DEFAULT_LOG):
        self.path = Path(path)

    def append(self, entry: ExperimentEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(entry), sort_keys=True)
        # Anhaengen mit O_APPEND, damit parallele Laeufe sich nicht ueberschreiben.
        with os.fdopen(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644), "a") as fh:
            fh.write(line + "\n")

    def entries(self, *, kind: str | None = None) -> list[ExperimentEntry]:
        if not self.path.exists():
            return []
        out: list[ExperimentEntry] = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                out.append(ExperimentEntry(**json.loads(raw)))
            except (json.JSONDecodeError, TypeError):
                continue
        return [e for e in out if kind is None or e.kind == kind]

    # ------------------------------------------------------------ Auswertung
    def variant_counts(self, *, kind: str | None = None) -> dict[str, int]:
        """Anzahl eindeutiger Varianten je Dimension.

        Seeds zaehlen NICHT als eigene Variante: mehrere Seeds derselben
        Konfiguration sind Wiederholungen derselben Hypothese, nicht
        verschiedene Hypothesen. Die Zahl, die fuer die Mehrfachtest-Korrektur
        zaehlt, ist ``distinct_configs``.
        """
        entries = self.entries(kind=kind)
        return {
            "runs": len(entries),
            "distinct_configs": len({e.variant_key for e in entries}),
            "distinct_fingerprints": len({e.fingerprint for e in entries}),
            "timeframes": len({e.timeframe for e in entries}),
            "reward_kinds": len({e.reward_kind for e in entries}),
            "cost_profiles": len({e.cost_profile for e in entries}),
            "hyperparam_sets": len({json.dumps(e.hyperparams, sort_keys=True) for e in entries}),
            "seeds": len({e.seed for e in entries if e.seed is not None}),
        }

    def best(self, field_name: str = "sharpe", *, kind: str | None = None) -> ExperimentEntry | None:
        candidates = [e for e in self.entries(kind=kind) if getattr(e, field_name) is not None]
        if not candidates:
            return None
        return max(candidates, key=lambda e: getattr(e, field_name))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Erwartete Maximal-Sharpe bei ``n_trials`` nutzlosen Strategien.

    Das ist die Latte, die ein echtes Ergebnis ueberspringen muss. Sie waechst
    mit der Anzahl der Versuche - deshalb ist "ich habe 40 Konfigurationen
    probiert und eine hatte Sharpe 1,2" keine Aussage ohne diese Zahl.
    """
    if n_trials < 2 or sharpe_variance <= 0.0:
        return 0.0
    sd = math.sqrt(sharpe_variance)
    a = _NORM.inv_cdf(1.0 - 1.0 / n_trials)
    b = _NORM.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return sd * ((1.0 - EULER_MASCHERONI) * a + EULER_MASCHERONI * b)


def deflated_sharpe_ratio(
    observed_sharpe: float,
    *,
    n_trials: int,
    n_observations: int,
    sharpe_variance: float,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Wahrscheinlichkeit, dass die beobachtete Sharpe echt ist.

    ``observed_sharpe`` ist die NICHT annualisierte Sharpe je Beobachtung.
    Werte unter etwa 0,95 bedeuten: das Ergebnis ist mit reiner
    Mehrfachtestung erklaerbar.
    """
    if n_observations < 2:
        return 0.0
    threshold = expected_max_sharpe(n_trials, sharpe_variance)
    denom = 1.0 - skewness * observed_sharpe + (kurtosis - 1.0) / 4.0 * observed_sharpe ** 2
    if denom <= 0.0:
        return 0.0
    z = (observed_sharpe - threshold) * math.sqrt(n_observations - 1) / math.sqrt(denom)
    return float(_NORM.cdf(z))


def overfitting_warning(
    log: ExperimentLog,
    *,
    best_sharpe_annualized: float,
    bars_per_year: float,
    n_observations: int,
    kind: str | None = None,
) -> str:
    """Textwarnung mit Variantenzahl und deflationierter Sharpe."""
    counts = log.variant_counts(kind=kind)
    n_trials = max(1, counts["distinct_configs"])
    entries = [e for e in log.entries(kind=kind) if e.sharpe is not None]
    per_bar = best_sharpe_annualized / math.sqrt(bars_per_year) if bars_per_year > 0 else 0.0

    lines = [
        "Getestete Varianten (Seeds zaehlen nicht als Variante):",
        f"  Laeufe insgesamt          {counts['runs']}",
        f"  Eindeutige Konfigurationen {counts['distinct_configs']}",
        f"  davon Timeframes          {counts['timeframes']}",
        f"       Reward-Varianten     {counts['reward_kinds']}",
        f"       Kostenprofile        {counts['cost_profiles']}",
        f"       Hyperparametersaetze {counts['hyperparam_sets']}",
        f"       Seeds                {counts['seeds']}",
    ]

    if len(entries) >= 2:
        values = [e.sharpe / math.sqrt(bars_per_year) for e in entries]
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        threshold_bar = expected_max_sharpe(n_trials, variance)
        dsr = deflated_sharpe_ratio(
            per_bar, n_trials=n_trials, n_observations=n_observations,
            sharpe_variance=variance,
        )
        lines += [
            "",
            f"Beste Sharpe (annualisiert)      {best_sharpe_annualized:+.3f}",
            f"Erwartete Maximal-Sharpe bei {n_trials} nutzlosen Varianten "
            f"{threshold_bar * math.sqrt(bars_per_year):+.3f}",
            f"Deflationierte Sharpe-Ratio      {dsr:.4f}",
        ]
        if dsr < 0.95:
            lines += [
                "",
                "WARNUNG: Die deflationierte Sharpe-Ratio liegt unter 0,95. Das beste",
                "Ergebnis ist damit durch die Anzahl der getesteten Varianten erklaerbar",
                "und nicht als Nachweis eines Vorteils zu lesen. Entweder deutlich mehr",
                "Out-of-Sample-Daten verwenden oder die Variantensuche einschraenken.",
            ]
        else:
            lines += [
                "",
                "Die deflationierte Sharpe-Ratio liegt ueber 0,95. Das Ergebnis ist durch",
                "Mehrfachtestung allein nicht erklaerbar. Das ist eine notwendige, keine",
                "ausreichende Bedingung: es ersetzt den gesperrten Out-of-Sample-Block nicht.",
            ]
    else:
        lines += ["", "Zu wenige Laeufe mit Sharpe-Wert fuer eine Mehrfachtest-Korrektur."]

    lines += [
        "",
        "Bevorzuge Einstellungen, die ueber eine breite Parameterspanne funktionieren:",
        "eine Konfiguration, die nur bei genau einer Lernrate und genau einem",
        "Timeframe traegt, ist mit hoher Wahrscheinlichkeit an das Rauschen angepasst.",
    ]
    return "\n".join(lines)
