"""PPO-Training mit Early Stopping auf Trading-Kennzahlen.

Early Stopping laeuft bewusst nicht auf dem mittleren Episoden-Reward, den
Stable-Baselines3 von sich aus ueberwacht. Der Reward ist je nach
``reward.kind`` eine differentielle Sharpe-Ratio oder ein bestrafter P&L und
damit nicht direkt die Groesse, die interessiert. Stattdessen wird in
festen Abstaenden ein vollstaendiger deterministischer Backtest auf dem
Validierungsfenster gefahren und dessen Sharpe oder Nettorendite bewertet.

Bewertet wird dabei nicht der einzelne Messwert, sondern der Mittelwert der
letzten ``early_stopping.smoothing`` Auswertungen. Grund ist die Streuung der
Schaetzung selbst: der Standardfehler einer annualisierten Sharpe-Ratio ist
etwa ``sqrt(bars_per_year / n_bars)``. Auf H1 mit einem Validierungsfenster
von 90 Tagen (2.160 Bars) sind das +-2,01 -- bei einer wahren Sharpe von 0
liegt der Messwert in 95 % der Faelle zwischen -3,95 und +3,95. Wer unter
diesen Umstaenden das Maximum aus zwei Dutzend Auswertungen auswaehlt, zieht
den Gewinner einer Lotterie: rein zufaellig ist dort ein Wert von etwa +4,0
zu erwarten. Die Glaettung senkt die Zahl der effektiven Ziehungen und waehlt
einen Abschnitt, in dem das Modell durchgehend gut war, statt eines
Glueckstreffers. ``warn_sharpe_se`` schreibt den Standardfehler des konkreten
Fensters ins Log, damit die Groessenordnung sichtbar bleibt.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Muss vor dem Import von torch (ueber stable_baselines3) stehen, sonst liest
# die BLAS-Bibliothek die Variablen nicht mehr.
#
# PPO profitiert bei diesen Netzgroessen nicht von mehreren Threads, die
# Rollouts sind dafuer zu klein. Mehrere Trainings parallel bremsen sich
# dagegen massiv aus, wenn jeder Prozess alle Kerne mit Threads belegt:
# gemessen 1.137 Schritte/s mit einem Thread, gegen praktisch keinen
# Fortschritt bei drei Prozessen mit je vier Threads auf vier Kernen.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .benchmarks import BENCHMARK_OVERRIDES, merge_records
from .config import Config
from .dataset import EnvDataset
from .env import TradingEnv
from .metrics import Metrics, metrics_from_record

log = logging.getLogger(__name__)


def _expected_max(n_trials: int, variance: float) -> float:
    """Erwartetes Maximum von ``n_trials`` Ziehungen aus ``N(0, variance)``.

    Naeherung nach Bailey/Lopez de Prado. Hier nur fuer die Log-Ausgabe; die
    belastbare Variante steht in :mod:`rlmt5.experiment_log`.
    """
    from .experiment_log import expected_max_sharpe
    return expected_max_sharpe(n_trials, variance)

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))


@dataclass
class EvalPoint:
    timesteps: int
    metric_value: float
    metric_smoothed: float
    sharpe: float
    net_return: float
    max_drawdown: float
    n_trades: int
    is_best: bool


@dataclass
class TrainResult:
    seed: int
    timeframe: str
    reward_kind: str
    fingerprint: str
    model_path: str
    best_metric: float
    best_timesteps: int
    total_timesteps_run: int
    stopped_early: bool
    wall_seconds: float
    #: Mindestabstand, den ein neuer Bestwert ueberschreiten musste.
    selection_min_delta: float = 0.0
    #: Wie oft ein hoeherer Messwert verworfen wurde, weil er den Abstand
    #: nicht erreichte. Jeder davon waere vorher zum Bestwert geworden.
    n_rejected_by_delta: int = 0
    history: list[EvalPoint] = field(default_factory=list)
    final_val_metrics: dict | None = None

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path


def evaluate_model(
    model,
    dataset: EnvDataset,
    cfg: Config,
    *,
    deterministic: bool = True,
    apply_risk_limits: bool = False,
) -> Metrics:
    """Deterministischer Durchlauf durch alle Segmente eines Datasets.

    ``apply_risk_limits=False`` (Default) schaltet Drawdown-Stopp,
    Haltedauer-Limit und Wochenend-Flat ab. Grund: Die Benchmarks laufen
    ebenfalls ohne diese Eingriffe (siehe ``benchmarks.BENCHMARK_OVERRIDES``).
    Liefe der Agent mit Stopp, endete seine Episode frueher und seine Sharpe,
    CAGR und Drawdown bezoegen sich auf einen kuerzeren Zeitraum als die der
    Vergleichsmassstaebe - die Zahlen stuenden dann nebeneinander, ohne
    vergleichbar zu sein.

    Beim TRAINING bleiben die Limits aktiv: dort sind sie Teil des
    Lernsignals. Ob der Stopp im Testzeitraum gegriffen haette, wird ueber
    ``Metrics.max_drawdown`` sichtbar und in den Berichten gegen
    ``env.limits.max_drawdown_stop`` gestellt.
    """
    eval_cfg = cfg if apply_risk_limits else cfg.with_overrides(BENCHMARK_OVERRIDES)
    env = TradingEnv(dataset, eval_cfg, mode="eval")
    records = []
    for _ in range(env.n_segments):
        obs, _ = env.reset()
        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step(int(action))
            if terminated or truncated:
                records.append(info.get("episode_record", env.record))
                break
    merged = merge_records(records, eval_cfg.env.initial_equity)
    res = eval_cfg.resolved
    return metrics_from_record(
        merged, bars_per_year=res.bars_per_year, minutes_per_bar=res.timeframe.minutes,
        rf_rate=cfg.evaluation.metrics_rf_rate,
    )


class TradingEvalCallback(BaseCallback):
    """Backtest auf dem Validierungsfenster, Bestmodell und Early Stopping."""

    def __init__(
        self,
        val_dataset: EnvDataset,
        cfg: Config,
        *,
        eval_freq: int,
        patience: int,
        metric: str,
        best_model_path: Path,
        smoothing: int = 1,
        min_delta: float = 0.0,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.eval_freq = max(1, int(eval_freq))
        self.patience = max(1, int(patience))
        self.metric = metric
        self.smoothing = max(1, int(smoothing))
        # Mindestabstand, den ein neuer Bestwert ueberschreiten muss. Ohne ihn
        # ist die Auswahl das MAXIMUM ueber alle Auswertungen, und das Maximum
        # aus N Ziehungen mit Standardfehler SE liegt allein durch Zufall bei
        # etwa SE*sqrt(2 ln N): auf H1 mit 90 Tagen Validierung (SE 2.01) sind
        # das bei 24 Auswertungen +5.1. Gemessen wurde einmal eine
        # Validierungs-Sharpe von +4.15 bei einer Test-Sharpe von -1.79 --
        # genau dieser Fall. Der Wert wird in train() aus dem Fenster
        # gerechnet, nicht gesetzt.
        self.min_delta = max(0.0, float(min_delta))
        self.n_rejected_by_delta = 0
        self.best_model_path = Path(best_model_path)
        self.best_value = -np.inf
        self.best_timesteps = 0
        self.evals_without_improvement = 0
        self.history: list[EvalPoint] = []
        self.stopped_early = False
        self._window: list[float] = []

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True
        m = evaluate_model(self.model, self.val_dataset, self.cfg)
        value = float(getattr(m, self.metric))
        if not np.isfinite(value):
            value = -np.inf

        self._window.append(value)
        if len(self._window) > self.smoothing:
            self._window.pop(0)
        # Solange das Glaettungsfenster nicht gefuellt ist, steht noch kein
        # vergleichbarer Wert zur Verfuegung. Ein Einzelmesswert waere hier
        # genau der Glueckstreffer, den die Glaettung vermeiden soll.
        if len(self._window) < self.smoothing:
            smoothed = -np.inf
        else:
            smoothed = float(np.mean(self._window))

        # Ein neuer Bestwert muss den alten um mindestens min_delta
        # uebertreffen. Der erste endliche Wert kommt durch, weil best_value
        # mit -inf startet.
        improved = smoothed > self.best_value + self.min_delta
        if (not improved and np.isfinite(smoothed)
                and smoothed > self.best_value):
            self.n_rejected_by_delta += 1
        if improved:
            self.best_value = smoothed
            self.best_timesteps = int(self.num_timesteps)
            self.evals_without_improvement = 0
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.best_model_path)
        elif np.isfinite(smoothed):
            self.evals_without_improvement += 1

        self.history.append(EvalPoint(
            timesteps=int(self.num_timesteps), metric_value=value,
            metric_smoothed=smoothed if np.isfinite(smoothed) else float("nan"),
            sharpe=m.sharpe, net_return=m.net_return, max_drawdown=m.max_drawdown,
            n_trades=m.n_trades, is_best=improved,
        ))
        if np.isfinite(smoothed):
            self.logger.record(f"val/{self.metric}_smoothed", smoothed)
        for name, val in (("val/sharpe", m.sharpe), ("val/net_return", m.net_return),
                          ("val/max_drawdown", m.max_drawdown), ("val/n_trades", m.n_trades),
                          ("val/exposure", m.exposure), ("val/win_rate", m.win_rate)):
            self.logger.record(name, val)

        if self.verbose:
            avg = f"{smoothed:+.3f}" if np.isfinite(smoothed) else "  n/a"
            log.info(
                "Eval @ %8d Schritte: %s %+.3f  (Mittel %s)  Rendite %+7.2f %%  "
                "MaxDD %5.2f %%  Trades %5d%s",
                self.num_timesteps, self.metric, value, avg, m.net_return * 100,
                m.max_drawdown * 100, m.n_trades, "   <- bestes" if improved else "",
            )

        if self.evals_without_improvement >= self.patience:
            if self.verbose:
                log.info("Early Stopping: %d Auswertungen ohne Verbesserung von %s.",
                         self.patience, self.metric)
            self.stopped_early = True
            return False
        return True


def make_vec_env(dataset: EnvDataset, cfg: Config, *, seed: int, n_envs: int = 1,
                 monitor_dir: Path | None = None):
    def _factory(rank: int):
        def _init():
            env = TradingEnv(dataset, cfg, mode="train")
            env.reset(seed=seed + rank)
            path = str(monitor_dir / f"monitor_{rank}") if monitor_dir else None
            return Monitor(env, filename=path)
        return _init

    vec = DummyVecEnv([_factory(i) for i in range(n_envs)])
    if cfg.training.vecnormalize.enabled:
        vec = VecNormalize(vec, norm_obs=False,
                           norm_reward=cfg.training.vecnormalize.norm_reward)
    return vec


def train(
    cfg: Config,
    train_dataset: EnvDataset,
    val_dataset: EnvDataset,
    *,
    seed: int,
    out_dir: Path,
    tag: str = "",
    total_timesteps: int | None = None,
    n_envs: int = 1,
    verbose: int = 1,
) -> TrainResult:
    """Ein PPO-Modell trainieren und das beste nach Validierung behalten."""
    res = cfg.resolved
    hp = cfg.training.hyperparams
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{cfg.timeframe}_{cfg.reward.kind}_{cfg.costs.profile}_seed{seed}" + (f"_{tag}" if tag else "")
    best_path = out_dir / f"{name}_best"

    vec = make_vec_env(train_dataset, cfg, seed=seed, n_envs=n_envs)
    steps = int(total_timesteps if total_timesteps is not None else cfg.training.total_timesteps)

    model = PPO(
        cfg.training.policy,
        vec,
        learning_rate=hp.learning_rate,
        n_steps=hp.n_steps,
        batch_size=hp.batch_size,
        n_epochs=hp.n_epochs,
        gamma=res.gamma,          # aus max_holding abgeleitet, TF-parametrisch
        gae_lambda=hp.gae_lambda,
        clip_range=hp.clip_range,
        ent_coef=hp.ent_coef,
        vf_coef=hp.vf_coef,
        max_grad_norm=hp.max_grad_norm,
        normalize_advantage=cfg.training.normalize_advantage,
        policy_kwargs={"net_arch": list(cfg.training.net_arch)},
        tensorboard_log=str(Path(cfg.training.tensorboard_dir)),
        seed=seed,
        verbose=0,
        device="cpu",
    )

    callback = None
    if cfg.training.early_stopping.enabled:
        # PPO aktualisiert die Policy erst nach n_steps gesammelten Schritten.
        # Eine Auswertung zwischendurch bewertet dasselbe Modell erneut, kostet
        # Rechenzeit und verbraucht Patience-Schritte, ohne etwas Neues zu
        # messen. Die Frequenz wird daher auf ein Vielfaches von n_steps
        # gerundet (mindestens eines).
        rollout = hp.n_steps * max(1, n_envs)
        eval_freq = max(rollout, int(round(res.eval_freq_bars / rollout)) * rollout)
        if eval_freq != res.eval_freq_bars and verbose:
            log.info(
                "Auswertungsfrequenz von %d auf %d Schritte gerundet "
                "(Vielfaches des PPO-Rollouts von %d).",
                res.eval_freq_bars, eval_freq, rollout,
            )
        # Mindestabstand fuer einen neuen Bestwert.
        #
        # "auto" rechnet einen Standardfehler der geglaetteten Schaetzung auf
        # diesem Validierungsfenster: SE = sqrt(bars_per_year / n_bars),
        # geteilt durch sqrt(smoothing). Das war der Default und ist es NICHT
        # mehr: gemessen traegt die Validierung innerhalb einer Konfiguration
        # r = +0,255 echtes Signal, und eine 1-SE-Huerde wirft es weg. Ein
        # Lauf mit "auto" lag im Test-Median bei -0,38 gegen +0,44 ohne
        # Huerde, auf identischen 12 Fenstern. Siehe docs/RESULTS.md.
        glatt = max(1, cfg.training.early_stopping.smoothing)
        md_cfg = cfg.training.early_stopping.min_delta
        if md_cfg == "auto":
            if cfg.training.early_stopping.metric == "sharpe":
                min_delta = float(np.sqrt(res.bars_per_year
                                          / max(1, val_dataset.n_bars))
                                  / np.sqrt(glatt))
            else:
                min_delta = 0.0
        else:
            min_delta = float(md_cfg)
        callback = TradingEvalCallback(
            val_dataset, cfg,
            eval_freq=eval_freq,
            patience=cfg.training.early_stopping.patience_evals,
            metric=cfg.training.early_stopping.metric,
            best_model_path=best_path,
            smoothing=glatt,
            min_delta=min_delta,
            verbose=verbose,
        )
        if cfg.training.early_stopping.warn_sharpe_se and verbose:
            # Standardfehler der annualisierten Sharpe-Schaetzung auf diesem
            # Fenster. Daneben der Wert, den das Maximum aus so vielen
            # Auswertungen allein durch Zufall erreicht.
            n_evals = max(1, steps // eval_freq)
            se = float(np.sqrt(res.bars_per_year / max(1, val_dataset.n_bars)))
            eff = max(1, n_evals - cfg.training.early_stopping.smoothing + 1)
            se_smoothed = se / np.sqrt(cfg.training.early_stopping.smoothing)
            log.info(
                "Validierung %d Bars: Standardfehler der annualisierten Sharpe "
                "+-%.2f (geglaettet +-%.2f). Bei bis zu %d Auswertungen erreicht "
                "reiner Zufall ein Maximum von etwa %+.2f.",
                val_dataset.n_bars, se, se_smoothed, n_evals,
                _expected_max(eff, se_smoothed ** 2),
            )

    t0 = time.perf_counter()
    model.learn(total_timesteps=steps, callback=callback, tb_log_name=name,
                progress_bar=False)
    wall = time.perf_counter() - t0

    # Bestmodell laden, falls Early Stopping eines gespeichert hat.
    final_model = model
    if callback is not None and best_path.with_suffix(".zip").exists():
        final_model = PPO.load(best_path, device="cpu")
    else:
        final_model.save(best_path)

    final_metrics = evaluate_model(final_model, val_dataset, cfg)
    return TrainResult(
        seed=seed,
        timeframe=cfg.timeframe,
        reward_kind=cfg.reward.kind,
        fingerprint=cfg.fingerprint(),
        model_path=str(best_path.with_suffix(".zip")),
        best_metric=float(callback.best_value) if callback else float("nan"),
        best_timesteps=int(callback.best_timesteps) if callback else steps,
        total_timesteps_run=int(model.num_timesteps),
        stopped_early=bool(callback.stopped_early) if callback else False,
        wall_seconds=wall,
        selection_min_delta=float(callback.min_delta) if callback else 0.0,
        n_rejected_by_delta=(int(callback.n_rejected_by_delta)
                             if callback else 0),
        history=list(callback.history) if callback else [],
        final_val_metrics=final_metrics.as_dict(),
    )
