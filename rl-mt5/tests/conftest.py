import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_m1() -> pd.DataFrame:
    """Lueckenlose M1-OHLCV-Reihe, 60 Tage, deterministisch.

    60 Tage ergeben 1440 H1-Bars - genug, um nach dem Feature-Warmup
    (128 Bars) noch Trainings- und Testhaelften bilden zu koennen.
    """
    rng = np.random.default_rng(7)
    n = 60 * 1440
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    close = 40_000 * np.exp(np.cumsum(rng.normal(0, 0.0004, n)))
    spread = np.abs(rng.normal(0, 0.0006, n)) * close
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    vol = np.abs(rng.normal(10, 3, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx
    )


@pytest.fixture
def synthetic_h1(synthetic_m1) -> pd.DataFrame:
    from rlmt5.data import resample_ohlcv
    from rlmt5.timeframe import TimeframeRegistry

    tf = TimeframeRegistry.load().get("H1")
    out, _ = resample_ohlcv(synthetic_m1, tf)
    return out


@pytest.fixture
def make_env():
    """Factory fuer ein Environment mit exakt vorgegebenen Preisen.

    Damit lassen sich P&L und Kosten von Hand nachrechnen. Die Features sind
    Platzhalter (Nullen bis auf eine Rampe), weil hier die Mechanik geprueft
    wird, nicht die Signalqualitaet.
    """
    from rlmt5.config import Config
    from rlmt5.data_quality import Segment
    from rlmt5.dataset import EnvDataset
    from rlmt5.env import TradingEnv

    def _build(
        close,
        *,
        open_=None,
        atr=None,
        overrides=None,
        freq="1h",
        start="2024-01-01 06:00",
        mode="eval",
        n_features=4,
        window=1,
        seed=0,
    ):
        close = np.asarray(close, dtype=np.float64)
        n = len(close)
        open_ = np.asarray(open_, dtype=np.float64) if open_ is not None else close.copy()
        atr = np.asarray(atr, dtype=np.float64) if atr is not None else np.full(n, 100.0)
        idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")

        base = {
            "timeframe": {"1h": "H1", "1D": "D1", "5min": "M5", "4h": "H4"}[freq],
            "features": {"window": window},
            "env": {"episode": {"length": max(n - window - 2, 2), "min_start_offset": 0,
                                "random_start": False},
                    "limits": {"max_holding": 10_000, "max_drawdown_stop": 0.99}},
        }
        cfg = Config.load().with_overrides(_merge(base, overrides or {}))

        from rlmt5.costs import rollovers_in_bar
        profile = cfg.cost_profile
        interval = profile.swap.funding_interval_hours if profile.swap.mode == "funding_rate" else None
        rolls = rollovers_in_bar(idx, rollover_hour=profile.swap.rollover_hour_broker,
                                 interval_hours=interval)

        feats = np.zeros((n, n_features), dtype=np.float32)
        feats[:, 0] = np.linspace(-1.0, 1.0, n)          # erkennbare Rampe

        ds = EnvDataset(
            features=feats, open_=open_, high=np.maximum(open_, close),
            low=np.minimum(open_, close), close=close, atr=atr, rollovers=rolls,
            valid=np.ones(n, dtype=bool), index=idx,
            segments=(Segment(start=0, end=n, start_time=str(idx[0]), end_time=str(idx[-1])),),
            feature_names=tuple(f"f{i}" for i in range(n_features)),
            timeframe=cfg.timeframe, symbol="TEST",
        )
        env = TradingEnv(ds, cfg, mode=mode)
        env.reset(seed=seed)
        return env

    return _build


def _merge(base, override):
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
