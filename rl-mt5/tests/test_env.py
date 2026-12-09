"""Environment: Zeitablauf, Kosten, Swap, Limits.

Die ersten vier Tests sind die Akzeptanzkriterien aus docs/PLAN.md fuer P3.
Sie rechnen P&L und Kosten von Hand nach, statt sich auf das Environment
selbst als Referenz zu verlassen.
"""
import numpy as np
import pytest

from rlmt5.env import ACTION_TO_DIRECTION, OBS_LIMIT

SHORT, FLAT, LONG = 0, 1, 2


# ---------------------------------------------------------------- Zeitablauf
def test_fill_is_next_open_never_current_close(make_env):
    """Entscheidung auf Close(i), Ausfuehrung auf Open(i+1).

    Close(i) = 100, Open(i+1) = 150, Close(i+1) = 150. Wird korrekt zum Open
    gefuellt, entsteht aus der Bar kein Gewinn (150 -> 150) und der Agent
    verpasst die Kurslücke. Wuerde zum Close(i) gefuellt, erschiene ein
    Gewinn von 50 pro Einheit - der klassische Ein-Bar-Vorsprung.
    """
    env = make_env(
        close=[100.0, 150.0, 150.0, 150.0],
        open_=[100.0, 150.0, 150.0, 150.0],
        overrides={"costs": {"profile": "coinbase"},
                   "reward": {"normalize_by": "none"},
                   "env": {"limits": {"max_drawdown_stop": 0.99}}},
    )
    env.costs.p.spread.typical_usd = 0.0
    env.costs.p.spread.min_usd = 0.0
    env.costs.p.slippage.usd_per_side = 0.0
    env.costs.p.commission.mode = "none"

    _, _, _, _, info = env.step(LONG)
    assert info["pnl_gross"] == pytest.approx(0.0), (
        "Die Kurslücke von 100 auf 150 darf dem Agenten nicht zufallen: "
        "er war zum Zeitpunkt der Entscheidung flach."
    )


def test_gap_belongs_to_previous_position(make_env):
    """Die Kurslücke Close(i) -> Open(i+1) trifft die ALTE Position.

    Open(2) springt auf 120, Close(2) faellt zurueck auf 100.
      Wer schon long war, nimmt die Lücke mit (+20/Einheit) und verliert sie
      in der Bar wieder (-20/Einheit): netto 0.
      Wer erst zum Open(2) einsteigt, hat die Lücke nicht und traegt nur den
      Rueckgang: -20/Einheit.
    Die Differenz zwischen beiden Faellen ist genau die Lücke.
    """
    def run(first_action):
        env = make_env(
            close=[100.0, 100.0, 100.0, 100.0, 100.0],
            open_=[100.0, 100.0, 120.0, 100.0, 100.0],
            overrides={"costs": {"profile": "coinbase"}, "reward": {"normalize_by": "none"},
                       "env": {"position_size": {"lot": 0.10}}},
        )
        env.costs.p.spread.typical_usd = env.costs.p.spread.min_usd = 0.0
        env.costs.p.slippage.usd_per_side = 0.0
        env.costs.p.commission.mode = "none"
        env.step(first_action)
        _, _, _, _, info = env.step(LONG)
        return info["pnl_gross"], env.units

    held, units = run(LONG)       # war bereits long
    entered, _ = run(FLAT)        # steigt erst zum Open(2) ein

    assert held == pytest.approx(0.0)
    assert entered == pytest.approx(-20.0 * units)
    assert held - entered == pytest.approx(20.0 * units), (
        "Die Kurslücke muss der Position zufallen, die sie gehalten hat."
    )


def test_reward_does_not_depend_on_bar_t_plus_2(make_env):
    """Reward von Schritt i haengt nur von Bar i und i+1 ab."""
    prices = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    rewards_a, rewards_b = [], []
    for scale, store in ((1.0, rewards_a), (10.0, rewards_b)):
        close = prices.copy()
        close[3:] = [p * scale for p in close[3:]]      # alles ab Bar 3 veraendern
        env = make_env(close=close, open_=close,
                       overrides={"reward": {"normalize_by": "none"}})
        for _ in range(2):                               # Schritte rechnen Bar 1 und 2 ab
            _, r, term, trunc, _ = env.step(LONG)
            store.append(r)
            if term or trunc:
                break
    assert rewards_a[0] == pytest.approx(rewards_b[0])
    assert rewards_a[1] == pytest.approx(rewards_b[1])


def test_observation_contains_only_data_up_to_current_close(make_env):
    """Das Beobachtungsfenster endet auf der Entscheidungsbar."""
    env = make_env(close=np.linspace(100, 110, 12), window=3, n_features=2)
    obs, _ = env.reset(seed=1)
    i = env.i
    expected = env.ds.features[i - 2:i + 1].reshape(-1)
    np.testing.assert_allclose(obs[:expected.size], expected, rtol=0, atol=0)


def test_observation_within_declared_space(make_env):
    env = make_env(close=np.linspace(100, 200, 40), window=4)
    obs, _ = env.reset(seed=2)
    assert env.observation_space.contains(obs)
    for action in (LONG, SHORT, FLAT, LONG):
        obs, _, term, trunc, _ = env.step(action)
        assert env.observation_space.contains(obs)
        assert np.all(np.abs(obs) <= OBS_LIMIT + 1e-6)
        if term or trunc:
            break


# -------------------------------------------------------------------- Kosten
def test_round_turn_cost_matches_profile_by_hand(make_env):
    """Round-Turn-Kosten exakt nachgerechnet, Profil Tickmill.

    0.10 Lot, contract_size 1 -> 0.1 BTC. Spread 24.9 USD, halber Spread je
    Seite, Slippage 5 USD je Seite, Kommission 0.
        Eintritt: 0.1 * (24.9/2 + 5) = 1.745
        Austritt: 0.1 * (24.9/2 + 5) = 1.745
        Summe                        = 3.49
    """
    env = make_env(
        close=[50_000.0] * 6, open_=[50_000.0] * 6,
        overrides={"costs": {"profile": "tickmill"}, "reward": {"normalize_by": "none"},
                   "env": {"position_size": {"lot": 0.10}}},
    )
    env.costs.p.spread.stress_multiplier = 1.0
    _, _, _, _, entry = env.step(LONG)
    assert entry["cost"] == pytest.approx(0.1 * (24.9 / 2 + 5.0))
    _, _, _, _, exit_ = env.step(FLAT)
    assert exit_["cost"] == pytest.approx(0.1 * (24.9 / 2 + 5.0))
    assert entry["cost"] + exit_["cost"] == pytest.approx(3.49)


def test_reversal_trades_double_volume(make_env):
    """Long -> Short handelt zwei Lots Volumen, nicht eines."""
    env = make_env(
        close=[50_000.0] * 6, open_=[50_000.0] * 6,
        overrides={"costs": {"profile": "tickmill"}, "reward": {"normalize_by": "none"},
                   "env": {"position_size": {"lot": 0.10}}},
    )
    env.costs.p.spread.stress_multiplier = 1.0
    _, _, _, _, a = env.step(LONG)
    _, _, _, _, b = env.step(SHORT)
    assert b["traded_lots"] == pytest.approx(0.20)
    assert b["cost"] == pytest.approx(2 * a["cost"])


def test_ftmo_commission_is_percent_of_notional(make_env):
    """FTMO: 0.0325 % je Seite auf das Nominalvolumen."""
    env = make_env(
        close=[80_000.0] * 6, open_=[80_000.0] * 6,
        overrides={"costs": {"profile": "ftmo"}, "reward": {"normalize_by": "none"},
                   "env": {"position_size": {"lot": 0.10}}},
    )
    env.costs.p.spread.stress_multiplier = 1.0
    expected_commission = 0.1 * 80_000.0 * 0.0325 / 100.0
    expected_spread = 0.1 * 30.0 / 2
    expected_slip = 0.1 * 5.0
    _, _, _, _, info = env.step(LONG)
    assert info["cost"] == pytest.approx(expected_commission + expected_spread + expected_slip)


def test_spread_stress_multiplier_applies_on_violent_bars(make_env):
    env = make_env(
        close=[50_000.0, 50_000.0, 60_000.0, 60_000.0, 60_000.0],
        open_=[50_000.0, 50_000.0, 50_000.0, 60_000.0, 60_000.0],
        atr=[1_000.0] * 5,
        overrides={"costs": {"profile": "tickmill"}, "reward": {"normalize_by": "none"},
                   "env": {"position_size": {"lot": 0.10}}},
    )
    _, _, _, _, calm = env.step(LONG)        # Bar 1: keine Bewegung
    assert calm["spread_stressed"] is False
    env2 = make_env(
        close=[50_000.0, 60_000.0, 60_000.0, 60_000.0],
        open_=[50_000.0, 50_000.0, 60_000.0, 60_000.0],
        atr=[1_000.0] * 4,
        overrides={"costs": {"profile": "tickmill"}, "reward": {"normalize_by": "none"},
                   "env": {"position_size": {"lot": 0.10}}},
    )
    _, _, _, _, violent = env2.step(LONG)    # Bar 1: 50k -> 60k = 10 ATR
    assert violent["spread_stressed"] is True
    assert violent["cost"] > calm["cost"]


# ---------------------------------------------------------------------- Swap
def test_no_swap_without_crossing_rollover(make_env):
    """Position ueber drei Mittagsstunden auf H1 zahlt keinen Swap."""
    env = make_env(
        close=[50_000.0] * 6, open_=[50_000.0] * 6, freq="1h", start="2024-01-01 10:00",
        overrides={"costs": {"profile": "ftmo"}, "reward": {"normalize_by": "none"}},
    )
    total = 0.0
    for _ in range(3):
        _, _, _, _, info = env.step(LONG)
        total += info["swap"]
    assert total == pytest.approx(0.0)


def test_exactly_one_swap_over_midnight(make_env):
    """Position ueber Mitternacht zahlt genau einen Swap."""
    env = make_env(
        close=[50_000.0] * 6, open_=[50_000.0] * 6, freq="1h", start="2024-01-01 22:00",
        overrides={"costs": {"profile": "ftmo"}, "reward": {"normalize_by": "none"}},
    )
    swaps = []
    for _ in range(4):
        _, _, _, _, info = env.step(LONG)
        swaps.append(info["swap"])
    nonzero = [s for s in swaps if s != 0.0]
    assert len(nonzero) == 1, f"Erwartet genau einen Swap, erhalten {swaps}"
    expected = 0.1 * 50_000.0 * (10.0 / 100.0) / 365.0
    assert nonzero[0] == pytest.approx(expected)


def test_tickmill_free_days_delay_swap(make_env):
    """Tickmill: erste 5 Naechte swapfrei, ab der sechsten wird berechnet."""
    env = make_env(
        close=[50_000.0] * 12, open_=[50_000.0] * 12, freq="1D", start="2024-01-01",
        overrides={"costs": {"profile": "tickmill"}, "reward": {"normalize_by": "none"}},
    )
    swaps = []
    for _ in range(9):
        _, _, term, trunc, info = env.step(LONG)
        swaps.append(info["swap"])
        if term or trunc:
            break
    assert swaps[:5] == pytest.approx([0.0] * 5), f"Erste 5 Naechte muessen frei sein: {swaps}"
    assert all(s > 0.0 for s in swaps[5:]), f"Ab Nacht 6 muss Swap anfallen: {swaps}"


def test_funding_sign_is_inverted_for_shorts(make_env):
    """Perpetual-Funding: positiver Satz -> Long zahlt, Short erhaelt."""
    kw = dict(close=[50_000.0] * 8, open_=[50_000.0] * 8, freq="4h", start="2024-01-01 00:00",
              overrides={"costs": {"profile": "binance_futures"},
                         "reward": {"normalize_by": "none"}})
    long_env, short_env = make_env(**kw), make_env(**kw)
    long_swap = sum(long_env.step(LONG)[4]["swap"] for _ in range(4))
    short_swap = sum(short_env.step(SHORT)[4]["swap"] for _ in range(4))
    assert long_swap > 0.0 and short_swap < 0.0
    assert long_swap == pytest.approx(-short_swap)


def test_swap_counter_resets_on_new_position(make_env):
    """Nach einem Positionswechsel beginnt die Freitage-Zaehlung neu."""
    env = make_env(
        close=[50_000.0] * 20, open_=[50_000.0] * 20, freq="1D", start="2024-01-01",
        overrides={"costs": {"profile": "tickmill"}, "reward": {"normalize_by": "none"}},
    )
    for _ in range(7):
        env.step(LONG)
    assert env.nights_held >= 5
    env.step(FLAT)
    assert env.nights_held == 0
    _, _, _, _, info = env.step(LONG)
    assert info["swap"] == pytest.approx(0.0), "Neue Position muss wieder swapfrei starten"


# -------------------------------------------------------------------- Limits
def test_max_holding_forces_flat(make_env):
    env = make_env(
        close=[50_000.0] * 20, open_=[50_000.0] * 20,
        overrides={"env": {"limits": {"max_holding": 3}},
                   "reward": {"normalize_by": "none"}},
    )
    forced = None
    for step in range(8):
        _, _, term, trunc, info = env.step(LONG)
        if info["forced_flat"]:
            forced = step
            break
        if term or trunc:
            break
    assert forced is not None, "Haltedauer-Limit hat nicht gegriffen"
    assert env.pos == 0.0
    assert forced == 3, f"Flat nach 3 Bars erwartet, erfolgte nach {forced}"


def test_max_drawdown_terminates_episode(make_env):
    """Fallender Markt mit Long-Position -> Episode endet bei Erreichen des DD-Limits."""
    close = np.linspace(50_000.0, 10_000.0, 60)
    env = make_env(
        close=close, open_=close,
        overrides={"env": {"initial_equity": 1_000.0,
                           "limits": {"max_drawdown_stop": 0.20, "max_holding": 10_000}},
                   "reward": {"normalize_by": "none"}},
    )
    terminated = False
    for _ in range(60):
        _, _, term, trunc, info = env.step(LONG)
        if term:
            terminated = True
            assert info["drawdown"] >= 0.20
            break
        if trunc:
            break
    assert terminated, "Drawdown-Stopp hat nicht ausgeloest"
    assert env.record.terminated_by_drawdown


def test_episode_stays_within_segment(make_env):
    from rlmt5.data_quality import Segment
    env = make_env(close=np.linspace(100, 200, 80), window=2)
    env.ds.segments  # Segment deckt alles ab
    for seg in env.segments:
        assert seg.start >= 0 and seg.end <= env.ds.n_bars
    obs, _ = env.reset(seed=5)
    while True:
        _, _, term, trunc, _ = env.step(FLAT)
        assert env.i < env.ds.n_bars
        if term or trunc:
            break
    assert env.i <= env._segment.end - 1


def test_flat_on_episode_end_closes_position(make_env):
    env = make_env(
        close=[50_000.0] * 8, open_=[50_000.0] * 8,
        overrides={"env": {"limits": {"flat_on_episode_end": True}},
                   "reward": {"normalize_by": "none"}},
    )
    while True:
        _, _, term, trunc, info = env.step(LONG)
        if term or trunc:
            break
    assert env.pos == 0.0
    assert "episode_record" in info
    assert info["episode_record"].trades, "Zwangsliquidation muss einen Trade erzeugen"


# -------------------------------------------------------------------- Trades
def test_trade_accounting_pnl_matches_price_move(make_env):
    """Trade-P&L = Preisbewegung mal Einheiten minus Kosten."""
    env = make_env(
        close=[50_000.0, 50_000.0, 51_000.0, 51_000.0, 51_000.0],
        open_=[50_000.0, 50_000.0, 51_000.0, 51_000.0, 51_000.0],
        overrides={"costs": {"profile": "tickmill"}, "reward": {"normalize_by": "none"},
                   "env": {"position_size": {"lot": 0.10}}},
    )
    env.costs.p.spread.stress_multiplier = 1.0
    env.step(LONG)        # Fill bei Open(1) = 50_000
    _, _, _, _, info = env.step(FLAT)   # Fill bei Open(2) = 51_000
    trades = env.record.trades
    assert len(trades) == 1
    t = trades[0]
    assert t.direction == 1
    assert t.entry_price == pytest.approx(50_000.0)
    assert t.exit_price == pytest.approx(51_000.0)
    gross = 0.1 * (51_000.0 - 50_000.0)
    entry_cost = exit_cost = 0.1 * (24.9 / 2 + 5.0)
    assert t.pnl_net == pytest.approx(gross - entry_cost - exit_cost)
    assert t.is_win


def test_short_profits_when_price_falls(make_env):
    env = make_env(
        close=[50_000.0, 50_000.0, 49_000.0, 49_000.0, 49_000.0],
        open_=[50_000.0, 50_000.0, 49_000.0, 49_000.0, 49_000.0],
        overrides={"costs": {"profile": "coinbase"}, "reward": {"normalize_by": "none"},
                   "env": {"position_size": {"lot": 0.10}}},
    )
    env.costs.p.spread.typical_usd = env.costs.p.spread.min_usd = 0.0
    env.costs.p.slippage.usd_per_side = 0.0
    env.costs.p.commission.mode = "none"
    env.step(SHORT)
    _, _, _, _, info = env.step(FLAT)
    assert env.record.trades[0].pnl_net == pytest.approx(0.1 * 1_000.0)


def test_equity_equals_initial_plus_sum_of_pnl(make_env):
    env = make_env(close=np.linspace(50_000, 52_000, 40), window=2,
                   overrides={"reward": {"normalize_by": "none"}})
    total = 0.0
    while True:
        _, _, term, trunc, info = env.step(LONG if info_dir(env) else FLAT)
        total += info["pnl_net"]
        if term or trunc:
            break
    assert env.equity == pytest.approx(env.initial_equity + total)
    assert env.record.equity[-1] == pytest.approx(env.equity)


def info_dir(env) -> bool:
    return env.i % 2 == 0


# ------------------------------------------------------------------ Aktionen
def test_action_mapping(make_env):
    assert ACTION_TO_DIRECTION == (-1.0, 0.0, 1.0)
    env = make_env(close=[50_000.0] * 8, open_=[50_000.0] * 8)
    for action, expected_sign in ((SHORT, -1.0), (FLAT, 0.0), (LONG, 1.0)):
        env.reset(seed=0)
        env.step(action)
        assert np.sign(env.pos) == expected_sign


def test_invalid_action_raises(make_env):
    env = make_env(close=[50_000.0] * 8)
    with pytest.raises(ValueError, match="ausserhalb"):
        env.step(7)


def test_continuous_actions_not_silently_accepted(make_env):
    with pytest.raises(NotImplementedError, match="discrete3"):
        make_env(close=[50_000.0] * 8, overrides={"env": {"actions": "continuous"}})


def test_risk_pct_sizing_not_silently_accepted(make_env):
    with pytest.raises(NotImplementedError, match="fixed_lot"):
        make_env(close=[50_000.0] * 8,
                 overrides={"env": {"position_size": {"mode": "risk_pct"}}})


def test_lot_below_broker_minimum_raises(make_env):
    with pytest.raises(ValueError, match="min_lot"):
        make_env(close=[50_000.0] * 8,
                 overrides={"env": {"position_size": {"lot": 0.001}},
                            "costs": {"profile": "tickmill"}})


# ------------------------------------------------------------------ Stop-Out
def test_equity_cannot_go_negative(make_env):
    """Bei aufgebrauchtem Kapital greift der Stop-Out; Equity bleibt >= 0."""
    close = np.linspace(50_000.0, 100.0, 200)
    env = make_env(
        close=close, open_=close,
        overrides={"env": {"initial_equity": 500.0,
                           "limits": {"max_drawdown_stop": 0.999, "max_holding": 10_000}},
                   "reward": {"normalize_by": "none"}},
    )
    stopped = False
    for _ in range(200):
        _, _, term, trunc, _ = env.step(LONG)
        assert env.equity >= 0.0, "Equity darf nicht negativ werden"
        if term:
            stopped = env.record.stopped_out
            break
        if trunc:
            break
    assert stopped, "Stop-Out hat nicht ausgeloest"
    assert env.equity == 0.0
    assert env.pos == 0.0


def test_drawdown_never_exceeds_one(make_env):
    close = np.linspace(50_000.0, 100.0, 200)
    env = make_env(
        close=close, open_=close,
        overrides={"env": {"initial_equity": 500.0,
                           "limits": {"max_drawdown_stop": 0.999, "max_holding": 10_000}},
                   "reward": {"normalize_by": "none"}},
    )
    while True:
        _, _, term, trunc, info = env.step(LONG)
        assert info["drawdown"] <= 1.0 + 1e-12
        if term or trunc:
            break


def test_cagr_is_minus_one_on_total_loss():
    from rlmt5.metrics import compute_metrics
    m = compute_metrics([1_000.0, 500.0, 0.0], bars_per_year=8760, minutes_per_bar=60)
    assert m.cagr == pytest.approx(-1.0)
    assert m.net_return == pytest.approx(-1.0)


def test_recorded_pnl_ends_exactly_at_zero_on_stop_out(make_env):
    """Die aufgezeichnete P&L-Reihe muss die Equity genau auf 0 fuehren.

    Sonst baut merge_records eine Kurve, die unter 0 laeuft, und Drawdown
    sowie Rendite ueberschreiten 100 %.
    """
    close = np.linspace(50_000.0, 100.0, 200)
    env = make_env(
        close=close, open_=close,
        overrides={"env": {"initial_equity": 500.0,
                           "limits": {"max_drawdown_stop": 0.999, "max_holding": 10_000}},
                   "reward": {"normalize_by": "none"}},
    )
    while True:
        _, _, term, trunc, _ = env.step(LONG)
        if term or trunc:
            break
    assert env.record.stopped_out
    rebuilt = 500.0 + sum(env.record.pnl_net)
    assert rebuilt == pytest.approx(0.0, abs=1e-9)
    assert env.record.equity[-1] == pytest.approx(0.0)


def test_merged_metrics_never_exceed_total_loss(make_env):
    from rlmt5.benchmarks import merge_records
    from rlmt5.metrics import metrics_from_record

    close = np.linspace(50_000.0, 100.0, 200)
    env = make_env(
        close=close, open_=close,
        overrides={"env": {"initial_equity": 500.0,
                           "limits": {"max_drawdown_stop": 0.999, "max_holding": 10_000}},
                   "reward": {"normalize_by": "none"}},
    )
    while True:
        _, _, term, trunc, info = env.step(LONG)
        if term or trunc:
            rec = info.get("episode_record", env.record)
            break
    merged = merge_records([rec], 500.0)
    m = metrics_from_record(merged, bars_per_year=8760, minutes_per_bar=60)
    assert m.net_return >= -1.0 - 1e-9
    assert m.max_drawdown <= 1.0 + 1e-9


def test_eval_mode_covers_whole_window(make_env):
    """Der eval-Modus muss das gesamte Fenster abfahren.

    ``min_start_offset`` ist dafuer da, die zufaelligen Episodenstarts im
    Training von den Raendern wegzuschieben. Wird er auch in der Auswertung
    abgezogen, messen Backtest und Benchmark nur einen Teil des Zeitraums,
    waehrend die Kennzahlen weiter auf das ganze Fenster annualisiert werden.
    Gemessen am H1-Validierungsfenster waren das 1.409 von 2.160 Bars.
    """
    n, window, offset = 600, 8, 100
    env = make_env(
        close=np.linspace(40_000, 44_000, n),
        window=window,
        mode="eval",
        overrides={"env": {"episode": {"min_start_offset": offset}}},
    )
    assert env.res.env.min_start_offset == offset, "Test braucht einen Offset > 0"
    env.reset()
    assert env.i == env.segments[0].start + window - 1, (
        "eval startet nicht am ersten Bar mit gefuelltem Fenster"
    )

    steps = 0
    while True:
        _, _, term, trunc, _ = env.step(1)
        steps += 1
        if term or trunc:
            break
    # Abgefahren wird von window-1 bis zur letzten Abrechnungsbar.
    assert steps >= n - window - 1, (
        f"eval-Modus hat nur {steps} Schritte gemacht, erwartet >= {n - window - 1}"
    )


def test_train_mode_still_respects_min_start_offset(make_env):
    """Im Training bleibt der Offset wirksam."""
    n, window, offset = 600, 8, 100
    env = make_env(
        close=np.linspace(40_000, 44_000, n),
        window=window,
        mode="train",
        overrides={"env": {"episode": {"length": 50, "min_start_offset": offset,
                                       "random_start": True}}},
    )
    starts = []
    for seed in range(25):
        env.reset(seed=seed)
        starts.append(env.i)
    assert min(starts) >= env.segments[0].start + window - 1 + offset
    assert len(set(starts)) > 1, "zufaellige Starts erwartet"


def test_short_segment_is_used_with_shortened_episode(make_env):
    """Ein Abschnitt kuerzer als eine Episode darf nicht verworfen werden.

    Mit strikter Segmentierung an jeder Datenluecke entstehen viele kurze
    Abschnitte. Wer die volle Episodenlaenge verlangt, verwirft sie -- auf
    H1 waren das 16 % der Historie.
    """
    n = 300
    env = make_env(
        close=np.linspace(40_000, 41_000, n),
        window=4,
        mode="train",
        overrides={"env": {"episode": {"length": 2000, "min_length": 100,
                                       "min_start_offset": 50,
                                       "random_start": True}}},
    )
    assert env.segments, "kurzer Abschnitt wurde verworfen"
    env.reset(seed=1)
    steps = 0
    while True:
        _, _, term, trunc, _ = env.step(1)
        steps += 1
        if term or trunc:
            break
    assert steps >= 100, f"Episode auf nur {steps} Schritte gekuerzt, erwartet >= 100"


def test_min_start_offset_is_dropped_when_segment_too_short(make_env):
    """Passt nach dem Offset keine Mindestepisode mehr, entfaellt der Offset."""
    n = 200
    env = make_env(
        close=np.linspace(40_000, 41_000, n),
        window=4,
        mode="train",
        overrides={"env": {"episode": {"length": 150, "min_length": 120,
                                       "min_start_offset": 150,
                                       "random_start": True}}},
    )
    env.reset(seed=0)
    # Der Offset von 150 wuerde keine 120er Episode mehr zulassen.
    assert env.i < env.segments[0].start + 4 - 1 + 150
