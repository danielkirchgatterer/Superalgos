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
