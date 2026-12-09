"""Gymnasium-Environment fuer diskretes Long/Flat/Short-Trading.

Zeitablauf eines Schritts
-------------------------
Das ist der kritischste Teil des gesamten Projekts. Ein Fehler hier erzeugt
einen Backtest, der nicht reproduzierbar ist, und zwar zugunsten des Agenten.

::

    Bar i ist geschlossen.
      Beobachtung = Features[i-N+1 .. i]      (nur Daten bis Close(i))
      Agent waehlt Aktion a_i

    Uebergang zu Bar i+1:
      1. Kurslueckenergebnis: alte Position von Close(i) bis Open(i+1)
             gap_pnl = pos_alt * units * (Open(i+1) - Close(i))
      2. Ausfuehrung zum Open(i+1), nicht zum Close(i)
             gehandelt = |pos_neu - pos_alt|
             Kosten    = halber Spread + Slippage + Kommission
      3. Barergebnis: neue Position von Open(i+1) bis Close(i+1)
             bar_pnl = pos_neu * units * (Close(i+1) - Open(i+1))
      4. Swap, falls in Bar i+1 eine Rollover-Zeit liegt

    Reward_i = gap_pnl + bar_pnl - Kosten - Swap          (normalisiert)
    Naechste Beobachtung = Features[i-N+2 .. i+1]

Damit haengt ``Reward_i`` von den Bars ``i`` und ``i+1`` ab und von keiner
spaeteren. Die Beobachtung zum Zeitpunkt der Entscheidung enthaelt
ausschliesslich Daten bis Close(i). Beides ist durch Tests abgesichert
(``tests/test_env.py``).

Betriebsarten
-------------
``mode="train"``
    Zufaellige Episodenstarts innerhalb der Segmente, Laenge
    ``env.episode.length``. Deckt verschiedene Marktphasen ab.

``mode="eval"``
    Deterministischer Durchlauf: startet am ersten handelbaren Bar eines
    Segments und laeuft bis zu dessen Ende. ``episode.length`` wird
    ignoriert. Das ist der Modus fuer Backtests und Walk-Forward-Tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import Config
from .costs import CostModel
from .dataset import EnvDataset
from .rewards import StepOutcome, make_reward

#: Grenzen des Beobachtungsraums. Features sind durch den Scaler auf
#: +/- clip.sigma beschraenkt; die Zusatzfelder werden hier geclippt.
OBS_LIMIT = 10.0

#: Aktionen: 0 = Short, 1 = Flat, 2 = Long
ACTION_TO_DIRECTION = (-1.0, 0.0, 1.0)


@dataclass
class Trade:
    """Ein abgeschlossener Trade, fuer die Kennzahlen."""

    direction: int
    entry_index: int
    exit_index: int
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    lots: float
    bars_held: int
    pnl_net: float
    costs: float
    swap: float

    @property
    def is_win(self) -> bool:
        return self.pnl_net > 0.0


@dataclass
class EpisodeRecord:
    """Vollstaendiger Verlauf einer Episode, fuer Auswertung und Benchmarks."""

    start_index: int
    end_index: int
    equity: list[float] = field(default_factory=list)
    pnl_net: list[float] = field(default_factory=list)
    positions: list[float] = field(default_factory=list)
    costs: float = 0.0
    swap: float = 0.0
    trades: list[Trade] = field(default_factory=list)
    terminated_by_drawdown: bool = False
    stopped_out: bool = False

    @property
    def n_steps(self) -> int:
        return len(self.pnl_net)


class TradingEnv(gym.Env):
    """Long/Flat/Short auf einem :class:`EnvDataset`."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset: EnvDataset,
        cfg: Config,
        *,
        mode: Literal["train", "eval"] = "train",
        seed: int | None = None,
    ):
        super().__init__()
        if cfg.env.actions != "discrete3":
            raise NotImplementedError(
                f"env.actions={cfg.env.actions!r} ist noch nicht implementiert. "
                f"Aktuell nur 'discrete3' (Long/Flat/Short)."
            )
        if cfg.env.execution.fill != "next_open":               # pragma: no cover
            raise ValueError("execution.fill muss 'next_open' sein.")
        if cfg.env.position_size.mode != "fixed_lot":
            raise NotImplementedError(
                f"position_size.mode={cfg.env.position_size.mode!r} ist noch nicht "
                f"implementiert. Aktuell nur 'fixed_lot'."
            )

        self.ds = dataset
        self.cfg = cfg
        self.res = cfg.resolved
        self.mode = mode
        self.costs = CostModel(cfg.cost_profile)
        self.reward_fn = make_reward(cfg.reward)

        self.window = self.res.features.window
        self.episode_length = self.res.env.episode_length
        self.min_episode_length = self.res.env.min_episode_length
        self.max_holding = self.res.env.max_holding
        self.min_holding = self.res.env.min_holding
        self.min_start_offset = self.res.env.min_start_offset
        self.max_dd = float(cfg.env.limits.max_drawdown_stop)
        self.flat_on_end = bool(cfg.env.limits.flat_on_episode_end)
        self.force_flat_weekend = bool(cfg.env.limits.force_flat_before_weekend)

        self.lots = self.costs.round_lots(cfg.env.position_size.lot)
        if self.lots <= 0.0:
            raise ValueError(
                f"env.position_size.lot={cfg.env.position_size.lot} liegt unter "
                f"min_lot={cfg.cost_profile.min_lot} des Profils "
                f"{cfg.cost_profile.name!r}."
            )
        self.units = self.lots * self.costs.contract_size
        self.initial_equity = float(cfg.env.initial_equity)

        # Mindestlaenge eines handelbaren Abschnitts.
        #
        # ``min_start_offset`` schiebt im Trainingsmodus die zufaelligen
        # Episodenstarts von den Raendern des Abschnitts weg. Im eval-Modus
        # gilt er NICHT: dort wird das Fenster vollstaendig abgefahren, sonst
        # messen Backtest und Benchmark nur einen Teil des Zeitraums und alle
        # Kennzahlen beziehen sich auf eine kuerzere Strecke als angegeben.
        if mode == "train":
            # Nicht die volle Episodenlaenge verlangen: ``reset`` kuerzt die
            # Episode auf das Abschnittsende. Wer hier die volle Laenge
            # fordert, verwirft Abschnitte, die eine kuerzere Episode noch
            # tragen koennten -- auf H1 sind das 16 % der Historie.
            min_bars = self.window + self.min_episode_length + 1
        else:
            min_bars = self.window + 2 + 1
        self.segments = self.ds.tradable_segments(min_bars)
        if not self.segments:
            raise ValueError(
                f"Kein handelbarer Abschnitt mit mindestens {min_bars} Bars "
                f"(Fenster {self.window}"
                + (f" + Mindestepisode {self.min_episode_length}"
                   if mode == "train" else " + 2")
                + " + 1). "
                f"Dataset hat {self.ds.n_bars} Bars in {len(self.ds.segments)} Segmenten. "
                f"Zeitraum verlaengern oder env.episode.length verkleinern."
            )
        self._segment_weights = np.array([s.length for s in self.segments], dtype=np.float64)
        self._segment_weights /= self._segment_weights.sum()
        self._eval_cursor = 0

        n_obs = self.window * self.ds.n_features + 3
        self.observation_space = spaces.Box(
            low=-OBS_LIMIT, high=OBS_LIMIT, shape=(n_obs,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(ACTION_TO_DIRECTION))
        if seed is not None:
            self.reset(seed=seed)

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.mode == "train":
            k = int(self.np_random.choice(len(self.segments), p=self._segment_weights))
            seg = self.segments[k]
            lo = seg.start + self.window - 1
            # ``min_start_offset`` schiebt den Start nur, solange danach noch
            # eine Mindestepisode in den Abschnitt passt.
            if lo + self.min_start_offset + self.min_episode_length + 1 <= seg.end:
                lo += self.min_start_offset
            hi = seg.end - self.episode_length - 1
            if hi <= lo:
                # Abschnitt traegt keine ganze Episode: so weit streuen, wie
                # die Mindestepisode es erlaubt.
                hi = max(lo, seg.end - self.min_episode_length - 1)
            start = int(self.np_random.integers(lo, hi + 1)) if hi > lo else lo
            self._episode_end = min(start + self.episode_length, seg.end - 1)
        else:
            seg = self.segments[self._eval_cursor % len(self.segments)]
            self._eval_cursor += 1
            # Ohne ``min_start_offset``: die Auswertung faengt am ersten Bar an,
            # fuer den das Beobachtungsfenster gefuellt ist.
            start = seg.start + self.window - 1
            self._episode_end = seg.end - 1

        self.i = int(start)
        self._segment = seg
        self.pos = 0.0
        self.entry_price = 0.0
        self.entry_index = -1
        self.bars_in_position = 0
        self.nights_held = 0
        self.trade_pnl = 0.0
        self.trade_costs = 0.0
        self.trade_swap = 0.0
        self.equity = self.initial_equity
        self.peak_equity = self.initial_equity
        self.drawdown = 0.0
        self.steps = 0
        self.reward_fn.reset()
        self.record = EpisodeRecord(start_index=self.i, end_index=self._episode_end)
        self.record.equity.append(self.equity)
        return self._observation(), self._info(reward=0.0, outcome=None)

    def step(self, action: int):
        if not self.action_space.contains(int(action)):
            raise ValueError(f"Aktion {action!r} liegt ausserhalb von {self.action_space}.")

        i = self.i
        nxt = i + 1
        pos_before = self.pos

        # ---- Zielposition bestimmen -------------------------------------
        target = ACTION_TO_DIRECTION[int(action)] * self.lots
        forced_flat = False
        held = False
        if (self.min_holding > 0 and self.pos != 0.0
                and self.bars_in_position < self.min_holding
                and target != self.pos):
            # Mindesthaltedauer: die Position bleibt, die Aktion wird
            # ignoriert. Das muss VOR dem Haltedauer-Limit stehen, sonst
            # koennte min_holding einen erzwungenen Flat ueberstimmen.
            target = self.pos
            held = True
        if self.pos != 0.0 and self.bars_in_position >= self.max_holding:
            # Haltedauer-Limit: erzwungener Flat, unabhaengig von der Aktion.
            target = 0.0
            forced_flat = True
            held = False
        if self.force_flat_weekend and self._is_last_bar_before_weekend(nxt):
            target = 0.0
            forced_flat = True

        fill_price = float(self.ds.open_[nxt])
        close_prev = float(self.ds.close[i])
        close_next = float(self.ds.close[nxt])
        atr_next = float(self.ds.atr[nxt])

        # ---- 1) Kurslueckenergebnis der alten Position ------------------
        gap_pnl = pos_before * self.costs.contract_size * (fill_price - close_prev)

        # ---- 2) Ausfuehrung zum Open(i+1) -------------------------------
        # Kosten werden getrennt fuer das Schliessen der alten und das
        # Oeffnen der neuen Position gerechnet. Bei einer Umkehr Long -> Short
        # fallen beide an (doppeltes Volumen), und die Schliesskosten gehoeren
        # zum alten Trade, die Oeffnungskosten zum neuen. Ohne diese Trennung
        # waere die Trade-Statistik (Winrate, Profit-Faktor) verfaelscht,
        # obwohl die Equity-Kurve stimmt.
        changed = target != pos_before
        close_volume = abs(pos_before) if changed else 0.0
        open_volume = abs(target) if changed else 0.0
        traded = close_volume + open_volume

        # Der Stressaufschlag auf den Spread nutzt die realisierte Bewegung
        # der Abrechnungsbar. Diese Information erhaelt der Agent NICHT; sie
        # macht die Kosten nur konservativer, nie guenstiger.
        stressed = False
        if traded > 0.0 and self.costs.p.spread.stress_multiplier > 1.0 and atr_next > 0.0:
            move = abs(close_next - fill_price)
            stressed = move > self.costs.p.spread.stress_return_atr * atr_next
        cost_close = self.costs.transaction_cost(
            close_volume, fill_price, stressed=stressed).total
        cost_open = self.costs.transaction_cost(
            open_volume, fill_price, stressed=stressed).total
        cost_total = cost_close + cost_open

        # ---- 3) Barergebnis der neuen Position --------------------------
        bar_pnl = target * self.costs.contract_size * (close_next - fill_price)

        # ---- 4) Swap, nur bei ueberschrittener Rollover-Zeit ------------
        rollovers = int(self.ds.rollovers[nxt])
        swap = self.costs.swap_cost(
            target, close_next, rollovers=rollovers, nights_already_held=self.nights_held,
        )

        # ---- Positionsbuchhaltung ---------------------------------------
        closed_trade: Trade | None = None
        opened = False
        if changed:
            if pos_before != 0.0:
                # Die Kurslueckenbewegung und die Schliesskosten gehoeren noch
                # zum alten Trade. Der Swap gehoert zur neuen Position, weil er
                # erst in Bar i+1 anfaellt, in der die neue Position laeuft.
                closed_trade = Trade(
                    direction=int(np.sign(pos_before)),
                    entry_index=self.entry_index, exit_index=nxt,
                    entry_time=str(self.ds.index[self.entry_index]),
                    exit_time=str(self.ds.index[nxt]),
                    entry_price=self.entry_price, exit_price=fill_price,
                    lots=abs(pos_before), bars_held=self.bars_in_position,
                    pnl_net=self.trade_pnl + gap_pnl - cost_close,
                    costs=self.trade_costs + cost_close, swap=self.trade_swap,
                )
                self.trade_pnl = self.trade_costs = self.trade_swap = 0.0
            if target != 0.0:
                opened = True
                self.entry_price = fill_price
                self.entry_index = nxt
                self.bars_in_position = 1
                self.nights_held = rollovers
                self.trade_pnl = bar_pnl - cost_open - swap
                self.trade_costs = cost_open
                self.trade_swap = swap
            else:
                self.entry_price = 0.0
                self.entry_index = -1
                self.bars_in_position = 0
                self.nights_held = 0
        elif target != 0.0:
            self.bars_in_position += 1
            self.nights_held += rollovers
            self.trade_pnl += gap_pnl + bar_pnl - cost_total - swap
            self.trade_costs += cost_total
            self.trade_swap += swap
        self.pos = target

        # ---- Episodenende bestimmen -------------------------------------
        self.i = nxt
        self.steps += 1
        at_segment_end = nxt >= self._episode_end
        at_length_limit = self.mode == "train" and self.steps >= self.episode_length

        dd_before = self.drawdown
        equity_preview = self.equity + gap_pnl + bar_pnl - cost_total - swap
        peak_preview = max(self.peak_equity, equity_preview)
        dd_preview = 0.0 if peak_preview <= 0 else 1.0 - equity_preview / peak_preview
        terminated = dd_preview >= self.max_dd
        truncated = bool(at_segment_end or at_length_limit) and not terminated

        # ---- Zwangsliquidation am Episodenende --------------------------
        if (terminated or truncated) and self.flat_on_end and self.pos != 0.0:
            exit_cost = self.costs.transaction_cost(abs(self.pos), close_next)
            cost_total += exit_cost.total
            closing = Trade(
                direction=int(np.sign(self.pos)),
                entry_index=self.entry_index, exit_index=nxt,
                entry_time=str(self.ds.index[self.entry_index]),
                exit_time=str(self.ds.index[nxt]),
                entry_price=self.entry_price, exit_price=close_next,
                lots=abs(self.pos), bars_held=self.bars_in_position,
                pnl_net=self.trade_pnl - exit_cost.total,
                costs=self.trade_costs + exit_cost.total, swap=self.trade_swap,
            )
            self.record.trades.append(closing)
            self.pos = 0.0
            self.bars_in_position = 0
            self.nights_held = 0
            self.trade_pnl = self.trade_costs = self.trade_swap = 0.0

        # ---- Equity und Reward ------------------------------------------
        net = gap_pnl + bar_pnl - cost_total - swap
        equity_before = self.equity
        self.equity += net

        # Harter Stop-Out bei aufgebrauchtem Kapital. Das ist keine
        # konfigurierbare Risikoregel, sondern Kontorealitaet: ein Broker
        # schliesst die Position per Margin Call, die Equity kann nicht
        # negativ werden. Ohne diese Grenze liefen Benchmarks auf Renditen
        # unter -100 % und Drawdowns ueber 100 % hinaus.
        if self.equity <= 0.0:
            # Der aufgezeichnete Verlust wird auf das vorhandene Kapital
            # begrenzt, damit die Equity-Kurve genau auf 0 endet und
            # Kennzahlen wie Drawdown nicht ueber 100 % laufen. Der Reward
            # bleibt ungekappt: der Agent soll den vollen Fehler sehen.
            net = -equity_before
            self.equity = 0.0
            self.pos = 0.0
            self.bars_in_position = 0
            self.nights_held = 0
            self.trade_pnl = self.trade_costs = self.trade_swap = 0.0
            terminated = True
            truncated = False
            self.record.stopped_out = True

        self.peak_equity = max(self.peak_equity, self.equity)
        self.drawdown = 0.0 if self.peak_equity <= 0 else 1.0 - self.equity / self.peak_equity
        if self.drawdown >= self.max_dd:
            terminated = True
            truncated = False
            self.record.terminated_by_drawdown = True

        outcome = StepOutcome(
            pnl_gross=gap_pnl + bar_pnl, costs=cost_total, swap=swap,
            position_before=pos_before, position_after=self.pos, traded_lots=traded,
            equity=self.equity, peak_equity=self.peak_equity,
            drawdown=self.drawdown, drawdown_before=dd_before,
            atr=atr_next, units=self.units,
        )
        reward = float(self.reward_fn(outcome))

        if closed_trade is not None:
            self.record.trades.append(closed_trade)
        self.record.equity.append(self.equity)
        self.record.pnl_net.append(net)
        self.record.positions.append(self.pos)
        self.record.costs += cost_total
        self.record.swap += swap
        self.record.end_index = nxt

        if nxt + 1 >= self.ds.n_bars or nxt >= self._segment.end - 1:
            truncated = truncated or not terminated

        info = self._info(reward=reward, outcome=outcome)
        info["forced_flat"] = forced_flat
        info["held_by_min_holding"] = held
        info["opened"] = opened
        info["closed"] = closed_trade is not None
        info["spread_stressed"] = stressed
        if terminated or truncated:
            info["episode_record"] = self.record
        return self._observation(), reward, bool(terminated), bool(truncated), info

    # -------------------------------------------------------------- intern
    def _observation(self) -> np.ndarray:
        lo = self.i - self.window + 1
        win = self.ds.features[lo:self.i + 1].reshape(-1)
        atr = float(self.ds.atr[self.i])
        unrealized = 0.0
        if self.pos != 0.0 and atr > 0.0:
            direction = 1.0 if self.pos > 0 else -1.0
            unrealized = direction * (float(self.ds.close[self.i]) - self.entry_price) / atr
        extras = np.array([
            np.sign(self.pos),
            unrealized if self.cfg.env.observation.include_unrealized_pnl_atr else 0.0,
            (self.bars_in_position / self.max_holding)
            if self.cfg.env.observation.include_bars_in_position else 0.0,
        ], dtype=np.float32)
        obs = np.concatenate([win, extras]).astype(np.float32)
        return np.clip(obs, -OBS_LIMIT, OBS_LIMIT, out=obs)

    def _info(self, *, reward: float, outcome: StepOutcome | None) -> dict[str, Any]:
        info: dict[str, Any] = {
            "index": self.i,
            "time": self.ds.index[self.i],
            "price": float(self.ds.close[self.i]),
            "position": self.pos,
            "equity": self.equity,
            "drawdown": self.drawdown,
            "bars_in_position": self.bars_in_position,
            "reward": reward,
        }
        if outcome is not None:
            info |= {
                "pnl_net": outcome.pnl_net,
                "pnl_gross": outcome.pnl_gross,
                "cost": outcome.costs,
                "swap": outcome.swap,
                "traded_lots": outcome.traded_lots,
            }
        return info

    def _is_last_bar_before_weekend(self, index: int) -> bool:
        """True, wenn die naechste Bar auf einem anderen Wochenende liegt.

        Nur aktiv, wenn ``limits.force_flat_before_weekend`` gesetzt ist -
        relevant fuer Prop-Firm-Konten, die Wochenendhaltung untersagen.
        """
        if index + 1 >= self.ds.n_bars:
            return True
        now = self.ds.index[index]
        nxt = self.ds.index[index + 1]
        return bool(now.weekday() == 4 and nxt.weekday() != 4)

    @property
    def n_segments(self) -> int:
        return len(self.segments)
