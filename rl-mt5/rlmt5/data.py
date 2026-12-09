"""Datenbeschaffung und Resampling.

Zwei Quellen:

``binance_vision``
    Oeffentliche Binance-Archive (``data.binance.vision``). Monats- und
    Tagesarchive der M1-Klines ab 2017-08. Wird lokal gecacht und auf den
    Ziel-Timeframe resampelt. Laeuft in jeder Umgebung, auch ohne MT5.

``mt5``
    Broker-Daten ueber das offizielle ``MetaTrader5``-Python-Paket. Das Paket
    laeuft ausschliesslich unter Windows mit laufendem MT5-Terminal. Das sind
    die Daten, auf denen spaeter gehandelt wird; fuer die finale Validierung
    und den Live-Betrieb sind sie verbindlich.

Resampling-Konvention (identisch zu MT5):
    Der Zeitstempel einer Bar ist der BEGINN ihres Intervalls.
    ``label="left"``, ``closed="left"``. Eine H1-Bar 10:00 enthaelt die
    Minuten 10:00 bis 10:59 und ist mit Ablauf von 10:59 abgeschlossen.
"""
from __future__ import annotations

import io
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .timeframe import Timeframe

log = logging.getLogger(__name__)

BINANCE_VISION = "https://data.binance.vision/data/spot"
OHLCV = ["open", "high", "low", "close", "volume"]

# Spaltennamen der Binance-Kline-CSVs (stabil ueber alle Jahre)
_KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]


class DataError(RuntimeError):
    pass


# --------------------------------------------------------------------------- IO
def _http_get(url: str, timeout: int = 120) -> bytes:
    req = Request(url, headers={"User-Agent": "rl-mt5/1.0"})
    with urlopen(req, timeout=timeout) as resp:          # noqa: S310 (feste Host-Allowlist)
        return resp.read()


def _months(start: date, end: date) -> list[tuple[int, int]]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _days(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        out.append(d)
        d += timedelta(days=1)
    return out


def _parse_timestamp_unit(values: pd.Series) -> str:
    """Erkennt, ob Binance-Timestamps in ms oder us vorliegen.

    Binance hat die Einheit in den Archiven ab 2025 von Millisekunden auf
    Mikrosekunden umgestellt. Die Einheit wird je Datei aus der Groessen-
    ordnung bestimmt, statt sie anzunehmen.
    """
    sample = float(pd.to_numeric(values.iloc[0]))
    if sample > 1e17:
        return "ns"
    if sample > 1e14:
        return "us"
    if sample > 1e11:
        return "ms"
    if sample > 1e8:
        return "s"
    raise DataError(f"Timestamp {sample!r} nicht als Unix-Zeit interpretierbar.")


def _read_kline_zip(blob: bytes, source_name: str) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise DataError(f"{source_name}: kein CSV im Archiv.")
        with zf.open(names[0]) as fh:
            raw = fh.read()
    text = raw.decode("utf-8", errors="strict")
    # Neuere Archive enthalten eine Kopfzeile, aeltere nicht.
    has_header = text[:20].lower().startswith("open_time")
    df = pd.read_csv(
        io.StringIO(text),
        header=0 if has_header else None,
        names=None if has_header else _KLINE_COLS,
        usecols=range(6) if not has_header else None,
    )
    if has_header:
        df = df[_KLINE_COLS[:6]]
    df.columns = _KLINE_COLS[:6]
    unit = _parse_timestamp_unit(df["open_time"])
    df["open_time"] = pd.to_datetime(pd.to_numeric(df["open_time"]), unit=unit, utc=True)
    for col in OHLCV:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.set_index("open_time")[OHLCV]


# ------------------------------------------------------------------ binance_vision
def fetch_binance_m1(
    symbol: str,
    start: str | date,
    end: str | date,
    cache_dir: str | Path,
    max_workers: int = 8,
) -> pd.DataFrame:
    """M1-Klines aus den oeffentlichen Binance-Archiven.

    Monatsarchive, fuer den laufenden (unvollstaendigen) Monat Tagesarchive.
    Fehlende Archive werden protokolliert, nicht stillschweigend uebergangen.
    """
    start_d = pd.Timestamp(start).date()
    end_d = pd.Timestamp(end).date()
    cache = Path(cache_dir) / "binance_raw" / symbol
    cache.mkdir(parents=True, exist_ok=True)

    today = datetime.now(timezone.utc).date()
    last_complete_month = (today.replace(day=1) - timedelta(days=1))

    month_targets = [
        (y, m) for (y, m) in _months(start_d, end_d)
        if date(y, m, 1) <= last_complete_month.replace(day=1)
    ]
    day_targets: list[date] = []
    if end_d > last_complete_month:
        day_from = max(start_d, last_complete_month + timedelta(days=1))
        day_targets = [d for d in _days(day_from, min(end_d, today - timedelta(days=1)))]

    jobs: list[tuple[str, str, Path]] = []
    for y, m in month_targets:
        fname = f"{symbol}-1m-{y:04d}-{m:02d}.zip"
        jobs.append((f"{BINANCE_VISION}/monthly/klines/{symbol}/1m/{fname}", fname, cache / fname))
    for d in day_targets:
        fname = f"{symbol}-1m-{d.isoformat()}.zip"
        jobs.append((f"{BINANCE_VISION}/daily/klines/{symbol}/1m/{fname}", fname, cache / fname))

    missing: list[str] = []

    def _get(job: tuple[str, str, Path]) -> tuple[str, bytes | None]:
        url, fname, path = job
        if path.exists() and path.stat().st_size > 0:
            return fname, path.read_bytes()
        try:
            blob = _http_get(url)
        except HTTPError as exc:
            if exc.code == 404:
                return fname, None
            raise DataError(f"{fname}: HTTP {exc.code} von {url}") from exc
        except URLError as exc:
            raise DataError(f"{fname}: Netzwerkfehler ({exc.reason}) bei {url}") from exc
        path.write_bytes(blob)
        return fname, blob

    frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fname, blob in pool.map(_get, jobs):
            if blob is None:
                missing.append(fname)
                continue
            frames.append(_read_kline_zip(blob, fname))

    if not frames:
        raise DataError(
            f"Keine Archive fuer {symbol} im Zeitraum {start_d}..{end_d} geladen. "
            f"Fehlend: {len(missing)} Dateien."
        )
    if missing:
        log.warning("%d Binance-Archive nicht verfuegbar (404): %s%s",
                    len(missing), ", ".join(sorted(missing)[:5]),
                    " ..." if len(missing) > 5 else "")

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df.loc[str(start_d):str(end_d)]


def fetch_coinbase_candles(
    product: str = "BTC-USD",
    granularity: int = 3600,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Coinbase-Exchange-Candles als unabhaengige Zweitquelle (Cross-Check).

    Die API liefert maximal 300 Candles je Anfrage und wird hier seitenweise
    rueckwaerts abgefragt. Nur fuer Plausibilitaetspruefungen gedacht, nicht
    als Trainingsquelle.
    """
    import json
    from urllib.parse import urlencode

    base = f"https://api.exchange.coinbase.com/products/{product}/candles"
    end_ts = pd.Timestamp(end or datetime.now(timezone.utc)).tz_convert("UTC") \
        if end and pd.Timestamp(end).tzinfo else pd.Timestamp(end or datetime.now(timezone.utc), tz="UTC")
    start_ts = pd.Timestamp(start, tz="UTC") if start else end_ts - pd.Timedelta(days=30)

    rows: list[list[float]] = []
    cursor = end_ts
    while cursor > start_ts:
        window_start = max(start_ts, cursor - pd.Timedelta(seconds=granularity * 300))
        query = urlencode({
            "granularity": granularity,
            "start": window_start.isoformat().replace("+00:00", "Z"),
            "end": cursor.isoformat().replace("+00:00", "Z"),
        })
        chunk = json.loads(_http_get(f"{base}?{query}", timeout=60).decode())
        if not chunk:
            break
        rows.extend(chunk)
        cursor = window_start
    if not rows:
        raise DataError(f"Coinbase lieferte keine Candles fuer {product}.")
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df["open_time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("open_time").sort_index()
    return df[~df.index.duplicated(keep="first")][OHLCV]


# -------------------------------------------------------------------------- mt5
def fetch_mt5(
    symbol: str,
    timeframe: Timeframe,
    start: str | date,
    end: str | date,
    chunk_bars: int = 100_000,
) -> pd.DataFrame:
    """Broker-Historie ueber das MetaTrader5-Paket (nur Windows).

    Laedt in Blöcken rueckwaerts, weil ``copy_rates_range`` bei grossen
    Zeitraeumen abhaengig von den Terminal-Einstellungen abschneidet.
    Zusaetzlich wird die Symbolspezifikation mit zurueckgegeben, damit die
    Kostenannahmen gegen die echten Broker-Werte geprueft werden koennen
    (siehe :func:`mt5_symbol_spec`).
    """
    try:
        import MetaTrader5 as mt5                      # type: ignore[import-not-found]
    except ImportError as exc:                          # pragma: no cover - Windows-only
        raise DataError(
            "Das Paket 'MetaTrader5' ist nicht verfuegbar. Es laeuft nur unter Windows "
            "mit installiertem MT5-Terminal. Fuer Entwicklung/Forschung "
            "data.source='binance_vision' nutzen."
        ) from exc

    if not mt5.initialize():
        raise DataError(f"mt5.initialize() fehlgeschlagen: {mt5.last_error()}")
    try:
        tf_const = getattr(mt5, timeframe.mt5_timeframe)
        if not mt5.symbol_select(symbol, True):
            raise DataError(
                f"Symbol {symbol!r} konnte nicht aktiviert werden: {mt5.last_error()}. "
                f"Exakten Symbolnamen im Market Watch pruefen (Suffixe wie '.x' sind broker-spezifisch)."
            )
        start_ts = pd.Timestamp(start, tz="UTC").to_pydatetime()
        end_ts = pd.Timestamp(end, tz="UTC").to_pydatetime()

        frames: list[pd.DataFrame] = []
        cursor = end_ts
        while cursor > start_ts:
            rates = mt5.copy_rates_from(symbol, tf_const, cursor, chunk_bars)
            if rates is None or len(rates) == 0:
                break
            block = pd.DataFrame(rates)
            block["open_time"] = pd.to_datetime(block["time"], unit="s", utc=True)
            block = block.set_index("open_time")
            frames.append(block)
            oldest = block.index.min().to_pydatetime()
            if oldest >= cursor:
                break
            cursor = oldest - timedelta(minutes=timeframe.minutes)
        if not frames:
            raise DataError(f"MT5 lieferte keine Bars fuer {symbol} {timeframe.name}.")

        df = pd.concat(frames).sort_index()
        df = df[~df.index.duplicated(keep="first")]
        df = df.rename(columns={"tick_volume": "volume", "real_volume": "real_volume"})
        if "volume" not in df.columns:
            raise DataError("MT5-Daten enthalten keine Volumenspalte.")
        out = df[[c for c in OHLCV if c in df.columns]].copy()
        if "spread" in df.columns:
            out["spread_points"] = df["spread"]          # echter Broker-Spread je Bar
        return out.loc[str(pd.Timestamp(start).date()):str(pd.Timestamp(end).date())]
    finally:
        mt5.shutdown()


def mt5_symbol_spec(symbol: str) -> dict[str, object]:
    """Verbindliche Symbolspezifikation des Brokers auslesen.

    Liefert Contract Size, Lot-Grenzen, Swap-Modus und -Saetze, Spread-Modus
    und Tickgroesse. Diese Werte ueberschreiben jede recherchierte Annahme in
    ``config/costs/*.yaml``.
    """
    try:
        import MetaTrader5 as mt5                      # type: ignore[import-not-found]
    except ImportError as exc:                          # pragma: no cover
        raise DataError("Paket 'MetaTrader5' nicht verfuegbar (nur Windows).") from exc
    if not mt5.initialize():
        raise DataError(f"mt5.initialize() fehlgeschlagen: {mt5.last_error()}")
    try:
        if not mt5.symbol_select(symbol, True):
            raise DataError(f"Symbol {symbol!r} nicht verfuegbar: {mt5.last_error()}")
        info = mt5.symbol_info(symbol)
        if info is None:
            raise DataError(f"symbol_info({symbol!r}) lieferte None.")
        swap_modes = {0: "disabled", 1: "points", 2: "symbol_currency", 3: "margin_currency",
                      4: "deposit_currency", 5: "interest_current", 6: "interest_open",
                      7: "reopen_current", 8: "reopen_bid"}
        return {
            "name": info.name,
            "description": info.description,
            "currency_base": info.currency_base,
            "currency_profit": info.currency_profit,
            "contract_size": info.trade_contract_size,
            "min_lot": info.volume_min,
            "lot_step": info.volume_step,
            "max_lot": info.volume_max,
            "digits": info.digits,
            "point": info.point,
            "tick_size": info.trade_tick_size,
            "tick_value": info.trade_tick_value,
            "spread_current_points": info.spread,
            "spread_float": bool(info.spread_float),
            "swap_mode": swap_modes.get(info.swap_mode, str(info.swap_mode)),
            "swap_long": info.swap_long,
            "swap_short": info.swap_short,
            "swap_rollover3days": info.swap_rollover3days,   # 0=So ... 3=Mi
            "margin_initial": info.margin_initial,
            "trade_mode": info.trade_mode,
        }
    finally:
        mt5.shutdown()


# ------------------------------------------------------------------- resampling
@dataclass(frozen=True)
class ResampleReport:
    target: str
    bars_out: int
    bars_in: int
    incomplete_bars: int
    incomplete_ratio: float
    expected_subbars: int


def resample_ohlcv(
    m1: pd.DataFrame,
    timeframe: Timeframe,
    *,
    min_subbar_coverage: float = 0.5,
) -> tuple[pd.DataFrame, ResampleReport]:
    """M1-Bars auf den Ziel-Timeframe aggregieren.

    Konvention wie MT5: Zeitstempel ist der Intervallbeginn
    (``label='left'``, ``closed='left'``).

    Aggregat-Bars, die aus weniger als ``min_subbar_coverage`` der erwarteten
    Minutenbars entstehen, werden verworfen. Sonst entstuenden aus einzelnen
    Restminuten scheinbar vollwertige Bars, die spaeter wie echte Bars
    gehandelt wuerden.
    """
    if m1.empty:
        raise DataError("Resampling auf leerem DataFrame.")
    if not isinstance(m1.index, pd.DatetimeIndex):
        raise DataError("Index muss ein DatetimeIndex sein.")
    if timeframe.minutes == 1:
        out = m1[OHLCV].copy()
        return out, ResampleReport(timeframe.name, len(out), len(m1), 0, 0.0, 1)

    agg = m1.resample(timeframe.pandas_rule, label="left", closed="left").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        subbars=("close", "count"),
    )
    agg = agg.dropna(subset=["open", "high", "low", "close"])
    expected = timeframe.minutes
    threshold = max(1, int(round(expected * min_subbar_coverage)))
    incomplete = int((agg["subbars"] < threshold).sum())
    kept = agg[agg["subbars"] >= threshold].copy()
    report = ResampleReport(
        target=timeframe.name,
        bars_out=len(kept),
        bars_in=len(m1),
        incomplete_bars=incomplete,
        incomplete_ratio=incomplete / max(len(agg), 1),
        expected_subbars=expected,
    )
    return kept[OHLCV].astype(np.float64), report


# ------------------------------------------------------------------------ cache
def parquet_path(cache_dir: str | Path, symbol: str, timeframe: str, source: str) -> Path:
    return Path(cache_dir) / f"{source}_{symbol}_{timeframe}.parquet"


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd")
    return path


def load_parquet(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(f"Parquet {path} existiert nicht. Zuerst scripts/01_fetch_data.py ausfuehren.")
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataError(f"{path}: Index ist kein DatetimeIndex.")
    return df.sort_index()
