"""Konfigurations-Schema und TF-Aufloesung.

Alle Zeitangaben der Config werden hier einmal zentral in Bars des gewaehlten
Timeframes aufgeloest (``Config.resolved``). Jede andere Komponente nutzt
ausschliesslich die aufgeloesten Werte und rechnet selbst nicht mit Zeit.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .timeframe import Timeframe, TimeframeRegistry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TimeLike = int | float | str


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


# --------------------------------------------------------------------------- run
class RunCfg(_Base):
    name: str = "baseline"
    seed: int = 42
    seeds: list[int] = Field(default_factory=lambda: [42])
    artifacts_dir: str = "artifacts"
    deterministic_eval: bool = True


# -------------------------------------------------------------------------- data
class DataQualityCfg(_Base):
    # Anzahl fehlender Bars, die innerhalb eines Abschnitts toleriert wird.
    max_gap_bars: int = 0
    max_abs_return_atr: float = 15.0
    drop_duplicates: bool = True
    fail_on_ohlc_violation: bool = False


class CrossCheckCfg(_Base):
    enabled: bool = False
    source: Literal["coinbase"] = "coinbase"
    max_median_rel_dev: float = 0.005


class DataCfg(_Base):
    source: Literal["binance_vision", "mt5", "parquet"] = "binance_vision"
    symbol: str = "BTCUSDT"
    mt5_symbol: str = "BTCUSD"
    start: str
    end: str
    cache_dir: str = "artifacts/data"
    quality: DataQualityCfg = Field(default_factory=DataQualityCfg)
    cross_check: CrossCheckCfg = Field(default_factory=CrossCheckCfg)


# ---------------------------------------------------------------------- features
class FeatureSetCfg(_Base):
    log_return: bool = True
    atr_normalized_range: bool = True
    atr_normalized_body: bool = True
    atr_normalized_close_dist: bool = True
    rsi: bool = True
    macd: bool = True
    bollinger_width: bool = True
    volume_zscore: bool = True
    atr_relative: bool = True

    # Zweiter Satz, standardmaessig aus: der erste Walk-Forward lief ohne
    # sie, und ein Vergleich braucht den unveraenderten Ausgangspunkt.
    # Einschalten ueber das Profil features_v2 oder einzeln.
    returns_multibar: bool = False
    trend_slope: bool = False
    vol_ratio: bool = False
    atr_regime: bool = False
    range_position: bool = False
    time_of_day: bool = False
    day_of_week: bool = False


class PeriodsCfg(_Base):
    atr: TimeLike = 14
    rsi: TimeLike = 14
    macd_fast: TimeLike = 12
    macd_slow: TimeLike = 26
    macd_signal: TimeLike = 9
    bollinger: TimeLike = 20
    bollinger_std: float = 2.0
    sma_dist: TimeLike = 50
    volume_z: TimeLike = 96

    # Perioden des zweiten Satzes. In Kalenderzeit angegeben, damit sie
    # sich mit dem Timeframe mitbewegen: "1d" sind auf H1 24 Bars, auf M15
    # 96 und auf D1 eine.
    ret_mid: TimeLike = "1d"
    ret_long: TimeLike = "1w"
    trend_slope: TimeLike = "1d"
    vol_short: TimeLike = "12h"
    vol_long: TimeLike = "1w"
    atr_regime: TimeLike = "2w"
    range_pos: TimeLike = "1w"


class ClipCfg(_Base):
    enabled: bool = True
    sigma: float = 5.0


class ScalerCfg(_Base):
    kind: Literal["robust", "standard"] = "robust"
    fit_on: Literal["train_only"] = "train_only"   # bewusst ohne Alternative
    export_json: bool = True


class FeaturesCfg(_Base):
    period_mode: Literal["bars", "time"] = "bars"
    window: TimeLike = 32
    set: FeatureSetCfg = Field(default_factory=FeatureSetCfg)
    periods: PeriodsCfg = Field(default_factory=PeriodsCfg)
    clip: ClipCfg = Field(default_factory=ClipCfg)
    scaler: ScalerCfg = Field(default_factory=ScalerCfg)


# --------------------------------------------------------------------------- env
class PositionSizeCfg(_Base):
    mode: Literal["fixed_lot", "risk_pct"] = "fixed_lot"
    lot: float = 0.10
    risk_pct: float = 1.0
    atr_stop_mult: float = 2.0


class ExecutionCfg(_Base):
    fill: Literal["next_open"] = "next_open"       # harte Vorgabe, kein Alias


class EpisodeCfg(_Base):
    length: TimeLike = "90d"
    random_start: bool = True
    min_start_offset: TimeLike = "30d"
    # Kuerzeste Episode, die noch gefahren wird. Ein Abschnitt, der zwischen
    # dieser Laenge und ``length`` liegt, wird mit gekuerzter Episode genutzt
    # statt verworfen. Bei BTCUSD/H1 mit strikter Segmentierung an jeder
    # Datenluecke macht das den Unterschied zwischen 82 % und 98 % nutzbarer
    # Historie.
    min_length: TimeLike = "22d"


class LimitsCfg(_Base):
    max_holding: TimeLike = "14d"

    # Mindesthaltedauer: eine Position bleibt so lange offen, auch wenn die
    # Policy wechseln will. 0 schaltet es ab.
    #
    # Das ist eine harte Regel und absichtlich keine Reward-Strafe. Die
    # Strafe in reward.kind='penalized' hat die Handelsfrequenz im ersten
    # Walk-Forward nur von 230 auf 184 Trades je 90 Tage gedrueckt -- der
    # Agent nimmt die Strafe in Kauf, weil sie kleiner ist als der erhoffte
    # Gewinn. Eine Regel kann er nicht in Kauf nehmen. Sie senkt den
    # Verlust aus Kosten; einen Vorteil erzeugt sie nicht (siehe den
    # Null-Kosten-Lauf in docs/RESULTS.md).
    min_holding: TimeLike = 0
    max_drawdown_stop: float = 0.35
    flat_on_episode_end: bool = True
    force_flat_before_weekend: bool = False


class ObservationCfg(_Base):
    include_position: bool = True
    include_unrealized_pnl_atr: bool = True
    include_bars_in_position: bool = True


class EnvCfg(_Base):
    actions: Literal["discrete3", "continuous"] = "discrete3"
    initial_equity: float = 10_000.0
    position_size: PositionSizeCfg = Field(default_factory=PositionSizeCfg)
    execution: ExecutionCfg = Field(default_factory=ExecutionCfg)
    episode: EpisodeCfg = Field(default_factory=EpisodeCfg)
    limits: LimitsCfg = Field(default_factory=LimitsCfg)
    observation: ObservationCfg = Field(default_factory=ObservationCfg)


# ------------------------------------------------------------------------- costs
class CostsRefCfg(_Base):
    profile: str = "tickmill"

    # Stressfaktoren fuer die Sensitivitaetsanalyse. Ein Vorteil, der bei
    # doppeltem Spread verschwindet, ist keiner: der angesetzte Spread ist
    # eine Annahme, der echte weitet sich in genau den Momenten, in denen
    # ein Modell handeln will. Die Faktoren gehen in den Fingerprint ein,
    # damit ein Stresslauf nicht als eigenstaendiges Ergebnis durchgeht.
    # 0 ist erlaubt: ein Lauf ohne Kosten ist die Referenz, die zeigt, ob
    # ein Modell ueberhaupt Richtung erkennt oder ob auch brutto nichts da
    # ist. Das ist ein Diagnosewert, nie ein Ergebnis.
    spread_multiplier: float = Field(1.0, ge=0.0)
    slippage_multiplier: float = Field(1.0, ge=0.0)
    commission_multiplier: float = Field(1.0, ge=0.0)


class SpreadCfg(_Base):
    """Spread-Modell.

    ``fixed_usd`` nimmt den Spread als festen USD-Betrag. Das ist nur in
    einem engen Kursband richtig: der Kurs im Sample reicht von 4.000 bis
    120.000 USD, und ein fester Betrag von 24,90 USD ist dort einmal 0,62 %
    und einmal 0,02 % des Nominals. Das verzerrt jede Rechnung, die den
    ganzen Zeitraum umfasst, systematisch gegen die Fruehjahre.

    ``bps`` nimmt ihn als Anteil des Kurses, in Basispunkten. Das ist ueber
    einen 30-fachen Kursbereich das plausiblere Modell -- ein Broker laesst
    den Spread nicht bei 25 USD stehen, wenn der Kurs sich verzehnfacht.
    Der Wert wird aus dem offiziellen USD-Spread und dem Kurs abgeleitet,
    zu dem er quotiert war: ``bps = typical_usd / reference_price * 10000``.
    Dieser Referenzkurs ist nicht dokumentiert und damit eine Annahme.
    """

    mode: Literal["fixed_usd", "bps", "fixed_points", "from_data"] = "fixed_usd"
    typical_usd: float = 25.0
    min_usd: float = 10.0
    bps: float | None = None
    reference_price_usd: float | None = None
    min_bps: float = 0.0
    stress_multiplier: float = 1.0
    stress_return_atr: float = 2.0

    def resolved_bps(self) -> float:
        """Basispunkte, entweder direkt gesetzt oder aus USD und Referenzkurs."""
        if self.bps is not None:
            return float(self.bps)
        if self.reference_price_usd:
            return float(self.typical_usd) / float(self.reference_price_usd) * 10_000.0
        raise ValueError(
            "spread.mode='bps' braucht entweder 'bps' oder 'reference_price_usd', "
            "damit der offizielle USD-Spread in einen Anteil umgerechnet werden kann."
        )


class CommissionCfg(_Base):
    mode: Literal["per_lot_per_side", "percent_of_notional_per_side", "none"] = "none"
    usd_per_lot_per_side: float = 0.0
    pct_per_side: float = 0.0


class SlippageCfg(_Base):
    """Slippage je Seite. ``bps`` aus demselben Grund wie beim Spread.

    Achtung: der USD-Wert hat keine belastbare Quelle und macht bei den
    Standardwerten rund 29 % der Round-Trip-Kosten aus. Jede Aussage, die
    an den Kosten haengt, haengt damit an einer Annahme.
    """

    mode: Literal["fixed_usd", "bps", "none"] = "none"
    usd_per_side: float = 0.0
    bps_per_side: float | None = None
    reference_price_usd: float | None = None

    def resolved_bps_per_side(self) -> float:
        if self.bps_per_side is not None:
            return float(self.bps_per_side)
        if self.reference_price_usd:
            return float(self.usd_per_side) / float(self.reference_price_usd) * 10_000.0
        raise ValueError(
            "slippage.mode='bps' braucht 'bps_per_side' oder 'reference_price_usd'."
        )


class SwapCfg(_Base):
    mode: Literal["percent_per_year", "points_per_night", "funding_rate", "none"] = "none"
    long_pct_per_year: float = 0.0
    short_pct_per_year: float = 0.0
    long_points_per_night: float = 0.0
    short_points_per_night: float = 0.0
    free_days: int = 0
    triple_day: int | None = None
    rollover_hour_broker: int = 0
    funding_pct_per_interval: float = 0.0
    funding_interval_hours: int = 8


class ConstraintsCfg(_Base):
    weekend_holding_allowed: bool = True


class CostProfile(_Base):
    """Inhalt einer Datei unter ``config/costs/``."""

    name: str
    venue: Literal["cfd", "perp", "spot"] = "cfd"
    quote_currency: str = "USD"
    account_currency: str = "USD"
    contract_size: float = 1.0
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 10.0
    leverage: float = 1.0
    spread: SpreadCfg = Field(default_factory=SpreadCfg)
    commission: CommissionCfg = Field(default_factory=CommissionCfg)
    slippage: SlippageCfg = Field(default_factory=SlippageCfg)
    swap: SwapCfg = Field(default_factory=SwapCfg)
    constraints: ConstraintsCfg = Field(default_factory=ConstraintsCfg)

    @classmethod
    def load(cls, profile: str, root: Path | None = None) -> "CostProfile":
        root = root or (PROJECT_ROOT / "config" / "costs")
        path = Path(profile) if str(profile).endswith((".yaml", ".yml")) else root / f"{profile}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in root.glob("*.yaml"))
            raise FileNotFoundError(f"Kostenprofil {profile!r} nicht gefunden ({path}). Verfuegbar: {available}")
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------------ reward
class DiffSharpeCfg(_Base):
    eta: float = 0.01


class PenalizedCfg(_Base):
    drawdown_penalty: float = 0.5
    turnover_penalty: float = 0.0005
    holding_penalty: float = 0.0


class RewardCfg(_Base):
    kind: Literal["pnl", "diff_sharpe", "penalized"] = "pnl"
    scale: float = 1.0
    normalize_by: Literal["none", "atr", "equity"] = "atr"
    diff_sharpe: DiffSharpeCfg = Field(default_factory=DiffSharpeCfg)
    penalized: PenalizedCfg = Field(default_factory=PenalizedCfg)


# ---------------------------------------------------------------------- training
class HyperCfg(_Base):
    learning_rate: float = 5e-5
    n_steps: int = 2048
    batch_size: int = 256
    n_epochs: int = 10
    # "auto" leitet gamma aus env.limits.max_holding ab, siehe resolve().
    # Eine Zahl ueberschreibt das. Vorher stand hier ein fester Wert 0.999 fuer
    # JEDEN Timeframe -- die eine zeitabhaengige Groesse, die nicht
    # TF-parametrisch war. Auf D1 hiess das Horizont 1000 Bars fuer
    # Positionen, die nach 14 Bars zwangsweise geschlossen werden.
    gamma: float | str = "auto"
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


class VecNormCfg(_Base):
    enabled: bool = False
    norm_reward: bool = True


class EarlyStoppingCfg(_Base):
    enabled: bool = True
    eval_freq_bars: TimeLike = "30d"
    n_eval_episodes: int = 10
    patience_evals: int = 8
    metric: Literal["sharpe", "net_return"] = "sharpe"
    smoothing: int = Field(3, ge=1)
    warn_sharpe_se: bool = True
    # Mindestabstand, den ein neuer Bestwert ueberschreiten muss.
    # 0.0 (Default): jede Verbesserung zaehlt. "auto": ein Standardfehler
    # des Validierungsfensters.
    #
    # WARUM 0.0 DER DEFAULT IST: gemessen auf 294 (Validierung, Test)-Paaren
    # korreliert die Validierungs-Sharpe INNERHALB einer Konfiguration mit
    # r = +0,255 (95 %-Intervall [+0,14, +0,36]) mit der Test-Sharpe. Das
    # Signal ist schwach, aber nachweislich positiv. Eine 1-SE-Huerde wirft
    # es weg: ein Lauf mit "auto" lag im Test-Median bei -0,38 gegen +0,44
    # ohne Huerde (identische 12 Fenster). Siehe docs/RESULTS.md.
    min_delta: float | Literal["auto"] = 0.0


class TrainingCfg(_Base):
    total_timesteps: int = 1_000_000
    algo: Literal["PPO"] = "PPO"
    policy: str = "MlpPolicy"
    hyperparams: HyperCfg = Field(default_factory=HyperCfg)
    net_arch: list[int] = Field(default_factory=lambda: [128, 128])
    normalize_advantage: bool = True
    vecnormalize: VecNormCfg = Field(default_factory=VecNormCfg)
    early_stopping: EarlyStoppingCfg = Field(default_factory=EarlyStoppingCfg)
    tensorboard_dir: str = "artifacts/tb"


# ------------------------------------------------------------------ walk-forward
class FinalOOSCfg(_Base):
    enabled: bool = True
    fraction: float = 0.15
    locked: bool = True


class WalkForwardCfg(_Base):
    train_window: TimeLike = "540d"
    val_window: TimeLike = "90d"
    test_window: TimeLike = "90d"
    step: TimeLike = "90d"
    # "warmup" -> Abstand gleich dem Feature-Warmup des Timeframes.
    purge: TimeLike | Literal["warmup"] = "warmup"
    min_folds: int = 3
    final_oos: FinalOOSCfg = Field(default_factory=FinalOOSCfg)


class BenchmarksCfg(_Base):
    buy_and_hold: bool = True
    random_policy: bool = True
    random_seeds: int = 20


class EvaluationCfg(_Base):
    benchmarks: BenchmarksCfg = Field(default_factory=BenchmarksCfg)
    metrics_rf_rate: float = 0.0
    report_dir: str = "artifacts/reports"
    # Seed-Ensemble statt Seed-Auswahl. "" schaltet es ab.
    # Begruendung in rlmt5/ensemble.py.
    ensemble_mode: Literal["", "mean_prob", "vote"] = "mean_prob"


class MultiTFCfg(_Base):
    timeframes: list[str] = Field(default_factory=lambda: ["H1"])
    reward_kinds: list[str] = Field(default_factory=lambda: ["pnl"])
    report: str = "artifacts/reports/multi_tf_comparison.csv"


class ParityCfg(_Base):
    reference_bars: int = 500
    tolerance_feature: float = 1e-5
    tolerance_action_mismatch: float = 0.0


class ExportCfg(_Base):
    onnx_dir: str = "artifacts/onnx"
    onnx_opset: int = 15
    deterministic: bool = True
    parity: ParityCfg = Field(default_factory=ParityCfg)


# ------------------------------------------------------------------------ Config
class Config(_Base):
    timeframe: str = "H1"
    run: RunCfg = Field(default_factory=RunCfg)
    data: DataCfg
    features: FeaturesCfg = Field(default_factory=FeaturesCfg)
    env: EnvCfg = Field(default_factory=EnvCfg)
    costs: CostsRefCfg = Field(default_factory=CostsRefCfg)
    reward: RewardCfg = Field(default_factory=RewardCfg)
    training: TrainingCfg = Field(default_factory=TrainingCfg)
    walkforward: WalkForwardCfg = Field(default_factory=WalkForwardCfg)
    evaluation: EvaluationCfg = Field(default_factory=EvaluationCfg)
    multi_tf: MultiTFCfg = Field(default_factory=MultiTFCfg)
    export: ExportCfg = Field(default_factory=ExportCfg)

    @field_validator("timeframe")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="after")
    def _check_timeframe_known(self) -> "Config":
        TimeframeRegistry.load().get(self.timeframe)       # wirft bei Unbekannt
        return self

    # -- Laden ---------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> "Config":
        path = Path(path) if path else PROJECT_ROOT / "config" / "config.yaml"
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if overrides:
            raw = _deep_merge(raw, overrides)
        return cls.model_validate(raw)

    # -- Aufloesung ----------------------------------------------------------
    @property
    def tf(self) -> Timeframe:
        return TimeframeRegistry.load().get(self.timeframe)

    @property
    def cost_profile(self) -> CostProfile:
        p = CostProfile.load(self.costs.profile)
        m = self.costs
        if (m.spread_multiplier, m.slippage_multiplier,
                m.commission_multiplier) == (1.0, 1.0, 1.0):
            return p
        d = p.model_dump(mode="json")
        d["name"] = f"{p.name}_s{m.spread_multiplier:g}"
        d["spread"]["typical_usd"] *= m.spread_multiplier
        d["spread"]["min_usd"] *= m.spread_multiplier
        # Im bps-Modus haengen die Kosten an diesen Feldern, nicht an den
        # USD-Betraegen. Ohne sie waere die Sensitivitaetsanalyse auf dem
        # relativen Profil wirkungslos -- und das waere der schlimmere
        # Fehler: ein Vorteil, der nur deshalb haelt, weil der Stresstest
        # nichts gestresst hat.
        if d["spread"].get("bps") is not None:
            d["spread"]["bps"] *= m.spread_multiplier
        d["spread"]["min_bps"] = d["spread"].get("min_bps", 0.0) * m.spread_multiplier
        if d["slippage"].get("bps_per_side") is not None:
            d["slippage"]["bps_per_side"] *= m.slippage_multiplier
        d["slippage"]["usd_per_side"] *= m.slippage_multiplier
        d["commission"]["usd_per_lot_per_side"] *= m.commission_multiplier
        d["commission"]["pct_per_side"] *= m.commission_multiplier
        return CostProfile.model_validate(d)

    @property
    def resolved(self) -> "Resolved":
        return resolve(self)

    def fingerprint(self) -> str:
        """Stabiler Hash der Konfiguration. Identifiziert eine Variante."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def with_overrides(self, overrides: dict[str, Any]) -> "Config":
        merged = _deep_merge(self.model_dump(mode="json"), overrides)
        return Config.model_validate(merged)

    def artifacts(self, *parts: str) -> Path:
        p = PROJECT_ROOT / self.run.artifacts_dir
        for part in parts:
            p = p / part
        return p


# ---------------------------------------------------------------------- Resolved
@dataclass(frozen=True)
class ResolvedFeatures:
    window: int
    atr: int
    rsi: int
    macd_fast: int
    macd_slow: int
    macd_signal: int
    bollinger: int
    bollinger_std: float
    sma_dist: int
    volume_z: int

    #: Die Feature-Spalten, die tatsaechlich berechnet werden. Der Warmup
    #: zaehlt nur deren Fenster: wer ``volume_zscore`` abschaltet, soll
    #: nicht 96 Bars Historie dafuer verlieren, und der zweite Satz darf
    #: den Warmup nicht erhoehen, solange er aus ist.
    active: tuple[str, ...] = ()
    ret_mid: int = 24
    ret_long: int = 168
    trend_slope: int = 24
    vol_short: int = 12
    vol_long: int = 168
    atr_regime: int = 336
    range_pos: int = 168

    @property
    def warmup_bars(self) -> int:
        """Bars, die vor dem ersten gueltigen Feature-Vektor verworfen werden.

        Entspricht dem laengsten Indikatorfenster plus dem Rollfenster. Wird
        von Env und Walk-Forward genutzt, um Warmup-Bereiche auszuschliessen.
        """
        # Fensterlaenge je Feature-Spalte. Ein zu kurzer Warmup zeigt dem
        # Agenten Zahlen, die der EA live nie bilden kann -- derselbe
        # Fehlertyp wie Befund 20 in docs/LEAKAGE_FINDINGS.md.
        bedarf: dict[str, int] = {
            "log_return": 2,
            "atr_range": self.atr,
            "atr_body": self.atr,
            "atr_close_dist": max(self.atr, self.sma_dist),
            "rsi_centered": self.rsi,
            "macd_atr": self.macd_slow + self.macd_signal,
            "macd_hist_atr": self.macd_slow + self.macd_signal,
            "bb_width": self.bollinger,
            "volume_z": self.volume_z,
            "atr_rel": self.atr,
            "ret_mid": self.ret_mid + 1,
            "ret_long": self.ret_long + 1,
            "trend_slope": max(self.trend_slope, self.atr),
            "vol_ratio": max(self.vol_short, self.vol_long) + 1,
            "atr_regime": self.atr + self.atr_regime,
            "range_pos": self.range_pos,
            "hour_sin": 1, "hour_cos": 1, "dow_sin": 1, "dow_cos": 1,
        }
        if self.active:
            laengen = [bedarf[c] for c in self.active if c in bedarf]
        else:
            # Ohne Angabe konservativ alles annehmen, was der erste Satz
            # braucht. So bleibt ein von Hand gebautes ResolvedFeatures
            # (etwa in Tests) brauchbar.
            laengen = [bedarf[c] for c in (
                "atr_range", "atr_close_dist", "rsi_centered", "macd_atr",
                "bb_width", "volume_z",
            )]
        longest = max(laengen) if laengen else 1
        return longest + self.window

    @property
    def ema_convergence_bars(self) -> int:
        """Vorlauf, nach dem der EMA-Startwert keine Rolle mehr spielt.

        Wilder-Indikatoren (ATR, RSI) und SMA-basierte (Bollinger, SMA-Abstand,
        Volumen-Z) haben ein endliches Gedaechtnis: nach ``periode`` Bars ist
        der Startwert vollstaendig aus der Rechnung heraus. Der EMA hat das
        nicht. Mit ``y[0] = x[0]`` und ``alpha = 2/(p+1)`` klingt der Einfluss
        des Startwerts nur geometrisch ab, mit ``(1-alpha)**n``, und ist
        mathematisch nie exakt null.

        Praktisch heisst das: Python rechnet den MACD auf der gesamten
        Historie (hier gut 80.000 Bars), der EA im Strategy Tester oder im
        Livebetrieb dagegen auf dem Fenster, das ``CopyRates`` liefert. Sind
        diese Fenster unterschiedlich lang, unterscheiden sich MACD-Linie und
        Histogramm -- ohne Fehlermeldung, nur als stille Abweichung in der
        Beobachtung. Gemessen mit 168 Bars Vorlauf: 1.9e-06 auf ``macd_atr``,
        was in der Beobachtung nach ATR-Normierung auf 3.7e-04 anwaechst und
        die Paritaetsschwelle von 1e-05 reisst.

        Zurueckgegeben wird die Summe der Konvergenzlaengen beider Stufen der
        MACD-Kette (Preis-EMA und Signal-EMA auf der MACD-Linie) bei einer
        Zieltoleranz von 1e-12 -- eine konservative Obergrenze, weil beide
        Stufen gleichzeitig starten und ihre Fehler nicht addieren.
        """
        ziel = 1e-12
        bedarf = 0
        for periode in (self.macd_slow, self.macd_signal):
            alpha = 2.0 / (periode + 1.0)
            bedarf += int(math.ceil(math.log(ziel) / math.log(1.0 - alpha)))
        return bedarf

    @property
    def mql5_bars_needed(self) -> int:
        """Bars, die MQL5 mindestens braucht, um Python zu reproduzieren.

        Warmup (laengstes Indikatorfenster + Rollfenster) plus die
        EMA-Konvergenz. Weniger als das liefert eine andere Beobachtung als
        Python, auch wenn jede einzelne Formel stimmt.
        """
        return self.warmup_bars + self.ema_convergence_bars


@dataclass(frozen=True)
class ResolvedEnv:
    episode_length: int
    min_episode_length: int
    min_start_offset: int
    max_holding: int
    min_holding: int = 0


@dataclass(frozen=True)
class ResolvedWalkForward:
    train_window: int
    val_window: int
    test_window: int
    step: int
    purge: int

    @property
    def fold_span(self) -> int:
        return self.train_window + self.purge + self.val_window + self.purge + self.test_window


@dataclass(frozen=True)
class Resolved:
    """Alle zeitabhaengigen Groessen in Bars des gewaehlten Timeframes."""

    timeframe: Timeframe
    features: ResolvedFeatures
    env: ResolvedEnv
    walkforward: ResolvedWalkForward
    eval_freq_bars: int
    gamma: float = field(default=0.0)
    bars_per_year: float = field(default=0.0)
    annualization_sqrt: float = field(default=0.0)
    warnings: tuple[str, ...] = field(default=())

    def as_dict(self) -> dict[str, Any]:
        return {
            "timeframe": self.timeframe.name,
            "minutes_per_bar": self.timeframe.minutes,
            "bars_per_day": self.timeframe.bars_per_day,
            "bars_per_year": self.bars_per_year,
            "annualization_sqrt": self.annualization_sqrt,
            "features": self.features.__dict__ | {"warmup_bars": self.features.warmup_bars},
            "env": self.env.__dict__,
            "walkforward": self.walkforward.__dict__ | {"fold_span": self.walkforward.fold_span},
            "eval_freq_bars": self.eval_freq_bars,
            "gamma": self.gamma,
            "warnings": list(self.warnings),
        }


def resolve(cfg: Config) -> Resolved:
    tf = cfg.tf
    mode = cfg.features.period_mode
    p = cfg.features.periods

    warnings: list[str] = []

    def _period(field_name: str, value: TimeLike, minimum: int = 2) -> int:
        bars, clamped = tf.scale_period_checked(value, mode=mode, minimum=minimum)
        if clamped:
            warnings.append(
                f"features.periods.{field_name}={value!r} ergibt auf {tf.name} weniger als "
                f"{minimum} Bars und wurde auf {minimum} geklemmt. Das Feature verliert seine "
                f"beabsichtigte Bedeutung - setze einen expliziten Zeitwert (z. B. '14d') "
                f"oder deaktiviere es fuer diesen Timeframe."
            )
        return bars

    def _aktive_spalten(feature_set):
        from .features import active_features
        return active_features(feature_set)

    feats = ResolvedFeatures(
        window=tf.to_bars(cfg.features.window, minimum=1),
        atr=_period("atr", p.atr),
        rsi=_period("rsi", p.rsi),
        macd_fast=_period("macd_fast", p.macd_fast),
        macd_slow=_period("macd_slow", p.macd_slow, minimum=3),
        macd_signal=_period("macd_signal", p.macd_signal),
        bollinger=_period("bollinger", p.bollinger),
        bollinger_std=float(p.bollinger_std),
        sma_dist=_period("sma_dist", p.sma_dist),
        volume_z=_period("volume_z", p.volume_z),
        active=tuple(_aktive_spalten(cfg.features.set)),
        ret_mid=_period("ret_mid", p.ret_mid, minimum=1),
        ret_long=_period("ret_long", p.ret_long, minimum=1),
        trend_slope=_period("trend_slope", p.trend_slope, minimum=2),
        vol_short=_period("vol_short", p.vol_short, minimum=2),
        vol_long=_period("vol_long", p.vol_long, minimum=2),
        atr_regime=_period("atr_regime", p.atr_regime, minimum=2),
        range_pos=_period("range_pos", p.range_pos, minimum=2),
    )
    if feats.macd_slow <= feats.macd_fast:
        hint = (
            f"Im Modus period_mode='time' werden numerische Perioden als H1-Bars gelesen und "
            f"auf {tf.name} umgerechnet; MACD {p.macd_fast}/{p.macd_slow} fallen dabei unter die "
            f"Aufloesung dieses Timeframes. Setze explizite Zeitwerte, z. B. macd_fast: '12d', "
            f"macd_slow: '26d', macd_signal: '9d', oder nutze period_mode: 'bars'."
            if mode == "time" else
            f"Setze features.periods.macd_slow groesser als macd_fast."
        )
        raise ValueError(
            f"MACD-Perioden auf {tf.name} unbrauchbar: fast={feats.macd_fast}, slow={feats.macd_slow}. {hint}"
        )

    episode_length = tf.to_bars(cfg.env.episode.length, minimum=feats.window + 2)
    min_episode = min(
        tf.to_bars(cfg.env.episode.min_length, minimum=feats.window + 2),
        episode_length,
    )
    env = ResolvedEnv(
        episode_length=episode_length,
        min_episode_length=min_episode,
        min_start_offset=tf.to_bars(cfg.env.episode.min_start_offset, minimum=0),
        max_holding=tf.to_bars(cfg.env.limits.max_holding, minimum=1),
        min_holding=tf.to_bars(cfg.env.limits.min_holding, minimum=0),
    )
    if env.min_holding >= env.max_holding:
        warnings.append(
            f"env.limits.min_holding ({env.min_holding} Bars) ist nicht "
            f"kleiner als max_holding ({env.max_holding}). Damit wird jede "
            f"Position genau max_holding Bars gehalten und die Policy hat "
            f"keinen Einfluss auf den Ausstieg."
        )
    # Purge: "warmup" bindet den Abstand an den Feature-Warmup. Ein kuerzerer
    # Abstand laesst den ersten Bar des naechsten Fensters per
    # Indikator-Rueckschau noch auf Bars des vorigen Fensters zugreifen.
    if cfg.walkforward.purge == "warmup":
        purge_bars = feats.warmup_bars
    else:
        purge_bars = tf.to_bars(cfg.walkforward.purge, minimum=0)
        if purge_bars < feats.warmup_bars:
            warnings.append(
                f"walkforward.purge={cfg.walkforward.purge!r} ergibt {purge_bars} Bars, "
                f"der Feature-Warmup ist aber {feats.warmup_bars} Bars. Die ersten "
                f"{feats.warmup_bars - purge_bars} Bars jedes Fensters greifen per "
                f"Indikator-Rueckschau in das vorige Fenster. purge: \"warmup\" setzen."
            )
    wf = ResolvedWalkForward(
        train_window=tf.to_bars(cfg.walkforward.train_window),
        val_window=tf.to_bars(cfg.walkforward.val_window),
        test_window=tf.to_bars(cfg.walkforward.test_window),
        step=tf.to_bars(cfg.walkforward.step),
        purge=purge_bars,
    )
    # Diskontfaktor aus dem Environment ableiten, nicht raten. Eine Position
    # wird nach env.limits.max_holding Bars zwangsweise geschlossen; was
    # danach passiert, kann die jetzige Aktion nicht mehr verursachen.
    # gamma = 1 - 1/max_holding ist damit der laengste Horizont, ueber den die
    # Wertfunktion ueberhaupt etwas zu lernen hat. Alles darueber ist Rauschen,
    # das sie trotzdem fitten soll.
    gamma_cfg = cfg.training.hyperparams.gamma
    if isinstance(gamma_cfg, str):
        if gamma_cfg != "auto":
            raise ValueError(
                f"training.hyperparams.gamma={gamma_cfg!r}: erlaubt sind eine "
                f'Zahl in [0,1) oder "auto".')
        gamma = 1.0 - 1.0 / max(env.max_holding, 2)
        if env.max_holding < 10:
            warnings.append(
                f"max_holding ist nur {env.max_holding} Bars, abgeleitetes "
                f"gamma {gamma:.4f} ist sehr kurzsichtig. Auf grossen "
                f"Timeframes env.limits.max_holding pruefen.")
    else:
        gamma = float(gamma_cfg)
        if not 0.0 <= gamma < 1.0:
            raise ValueError(
                f"training.hyperparams.gamma={gamma}: muss in [0,1) liegen.")

    return Resolved(
        timeframe=tf,
        features=feats,
        env=env,
        walkforward=wf,
        eval_freq_bars=tf.to_bars(cfg.training.early_stopping.eval_freq_bars),
        gamma=gamma,
        bars_per_year=tf.bars_per_year,
        annualization_sqrt=tf.annualization_sqrt,
        warnings=tuple(warnings),
    )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out
