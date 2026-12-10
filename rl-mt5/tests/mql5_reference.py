"""Die Rechenvorschrift aus mql5/Include/RLFeatures.mqh, in Python.

Zweck und Grenze dieser Datei, unmissverstaendlich:

Sie bildet den MQL5-Code Zeile fuer Zeile nach, damit ein Test prueft, ob
die dort geschriebene Rechenvorschrift dieselbe ist wie in
``rlmt5/features.py``. Sie findet damit Logikfehler im MQL5-Code --
vertauschte Divisoren, falsche Zentrierung, falsche Initialisierung einer
Rekursion.

Sie beweist **nicht**:

* dass ``RLFeatures.mqh`` ueberhaupt kompiliert,
* dass MetaTrader dieselben Gleitkommawerte liefert (MQL5 rechnet in
  ``double``, hier wird numpy float64 verwendet -- gleiche Breite, aber
  andere Auswertungsreihenfolge im Compiler ist moeglich),
* dass die Bars des Brokers denen von Binance entsprechen.

Der echte Beweis ist ``mql5/RLParityTest.mq5`` gegen die exportierten
Referenzvektoren, im Strategy Tester auf Brokerdaten. Diese Datei ist die
Vorstufe, die verhindert, dass man dort Fehler sucht, die schon in der
Formel stecken.

Wird ``RLFeatures.mqh`` geaendert, muss diese Datei mitgeaendert werden.
``test_mql5_parity.py::test_reference_matches_mqh_source`` prueft darum, dass
beide Dateien dieselben Formeln nennen.
"""
from __future__ import annotations

import numpy as np

EMPTY = np.nan


def true_range(high, low, close):
    n = len(close)
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i],
                    abs(high[i] - close[i - 1]),
                    abs(low[i] - close[i - 1]))
    return tr


def wilder(x, period):
    n = len(x)
    out = np.full(n, EMPTY)
    if period <= 0 or n < period:
        return out
    out[period - 1] = float(np.sum(x[:period])) / period
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + x[i]) / period
    return out


def atr(high, low, close, period):
    return wilder(true_range(high, low, close), period)


def ema(x, period):
    n = len(x)
    out = np.empty(n)
    if n == 0:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = x[0]
    for i in range(1, n):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def rsi(close, period):
    n = len(close)
    out = np.full(n, EMPTY)
    if n < period + 1:
        return out
    gain = np.zeros(n)
    loss = np.zeros(n)
    for i in range(1, n):
        d = close[i] - close[i - 1]
        gain[i] = d if d > 0 else 0.0
        loss[i] = -d if d < 0 else 0.0

    ag = np.full(n, EMPTY)
    al = np.full(n, EMPTY)
    ag[period] = float(np.sum(gain[1:period + 1])) / period
    al[period] = float(np.sum(loss[1:period + 1])) / period
    for i in range(period + 1, n):
        ag[i] = (ag[i - 1] * (period - 1) + gain[i]) / period
        al[i] = (al[i - 1] * (period - 1) + loss[i]) / period

    for i in range(period, n):
        if al[i] == 0.0 and ag[i] == 0.0:
            out[i] = 50.0
        elif al[i] == 0.0:
            out[i] = 100.0
        elif ag[i] == 0.0:
            out[i] = 0.0
        else:
            out[i] = 100.0 - 100.0 / (1.0 + ag[i] / al[i])
    return out


def macd(close, fast, slow, signal):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def sma(x, period):
    """Wie RLSma: laufende Summe, die an jedem leeren Wert neu beginnt.

    Ohne den Neubeginn bliebe die Summe nach einem EMPTY_VALUE fuer immer
    unbrauchbar (in MQL5, weil DBL_MAX die Stellen frisst; hier, weil NaN
    sich fortpflanzt). Aufgefallen an atr_regime, das sma auf den ATR
    anwendet -- und der beginnt mit leeren Werten.
    """
    n = len(x)
    out = np.full(n, EMPTY)
    if period <= 0 or n < period:
        return out
    s = 0.0
    gueltig = 0
    for i in range(n):
        if np.isnan(x[i]):
            s = 0.0
            gueltig = 0
            continue
        s += float(x[i])
        gueltig += 1
        if gueltig > period:
            s -= float(x[i - period])
            gueltig = period
        if gueltig == period:
            out[i] = s / period
    return out


def rolling_std(x, period):
    """Divisor N, zwei Durchgaenge -- wie RLRollingStd."""
    n = len(x)
    out = np.full(n, EMPTY)
    if period <= 0 or n < period:
        return out
    for i in range(period - 1, n):
        w = x[i - period + 1:i + 1]
        if np.any(np.isnan(w)):
            continue
        m = float(np.sum(w)) / period
        v = float(np.sum((w - m) ** 2)) / period
        out[i] = np.sqrt(v)
    return out


def rolling_zscore(x, period):
    mean = sma(x, period)
    sd = rolling_std(x, period)
    out = np.full(len(x), EMPTY)
    for i in range(len(x)):
        if np.isnan(mean[i]) or np.isnan(sd[i]):
            continue
        out[i] = 0.0 if sd[i] <= 0.0 else (x[i] - mean[i]) / sd[i]
    return out


def rolling_max(x, period):
    """Wie RLRollingMax: leeres Fenster bleibt leer."""
    n = len(x)
    out = np.full(n, EMPTY)
    if period <= 0 or n < period:
        return out
    for i in range(period - 1, n):
        w = x[i - period + 1:i + 1]
        if np.any(np.isnan(w)):
            continue
        out[i] = float(np.max(w))
    return out


def rolling_min(x, period):
    n = len(x)
    out = np.full(n, EMPTY)
    if period <= 0 or n < period:
        return out
    for i in range(period - 1, n):
        w = x[i - period + 1:i + 1]
        if np.any(np.isnan(w)):
            continue
        out[i] = float(np.min(w))
    return out


def linreg_slope(x, period):
    """Wie RLLinregSlope: Steigung in Werteinheiten je Bar."""
    n = len(x)
    out = np.full(n, EMPTY)
    if period < 2 or n < period:
        return out
    x_bar = (period - 1) / 2.0
    nenner = float(np.sum((np.arange(period) - x_bar) ** 2))
    if nenner <= 0.0:
        return out
    for i in range(period - 1, n):
        w = x[i - period + 1:i + 1]
        if np.any(np.isnan(w)):
            continue
        y_bar = float(np.sum(w)) / period
        zaehler = 0.0
        for k in range(period):
            zaehler += (k - x_bar) * (float(w[k]) - y_bar)
        out[i] = zaehler / nenner
    return out


FEATURE_ORDER = (
    "log_return", "atr_range", "atr_body", "atr_close_dist", "rsi_centered",
    "macd_atr", "macd_hist_atr", "bb_width", "volume_z", "atr_rel",
    # Zweiter Satz. In RLFeatures.mqh im Block ``if(RL_FEATURE_COUNT >= 20)``,
    # hier ueber ``n_features`` von compute_features.
    "ret_mid", "ret_long", "trend_slope", "vol_ratio", "atr_regime",
    "range_pos", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
)


def compute_features(open_, high, low, close, volume, periods,
                     times=None, n_features=10):
    """Wie RLComputeFeatures. ``periods`` ist ein dict mit den Perioden.

    ``n_features`` entspricht RL_FEATURE_COUNT: bei 20 wird der zweite Satz
    mitgerechnet, und dann sind ``times`` (Epoch-Sekunden je Bar) Pflicht --
    in MQL5 ist das ``rates[].time``.
    """
    n = len(close)
    feat = np.full((n, n_features), EMPTY)
    if n <= 1:
        return feat

    a = atr(high, low, close, periods["atr"])
    r = rsi(close, periods["rsi"])
    line, sig, hist = macd(close, periods["macd_fast"], periods["macd_slow"],
                           periods["macd_signal"])
    bbm = sma(close, periods["bollinger"])
    bbs = rolling_std(close, periods["bollinger"])
    smad = sma(close, periods["sma_dist"])
    volz = rolling_zscore(volume, periods["volume_z"])
    k = periods["bollinger_std"]

    for i in range(1, n):
        if np.isnan(a[i]) or a[i] <= 0.0:
            continue
        feat[i, 0] = (np.log(close[i] / close[i - 1])
                      if close[i] > 0 and close[i - 1] > 0 else EMPTY)
        feat[i, 1] = (high[i] - low[i]) / a[i]
        feat[i, 2] = (close[i] - open_[i]) / a[i]
        feat[i, 3] = EMPTY if np.isnan(smad[i]) else (close[i] - smad[i]) / a[i]
        feat[i, 4] = EMPTY if np.isnan(r[i]) else r[i] / 100.0 - 0.5
        feat[i, 5] = line[i] / a[i]
        feat[i, 6] = hist[i] / a[i]
        feat[i, 7] = (EMPTY if np.isnan(bbm[i]) or np.isnan(bbs[i]) or bbm[i] <= 0.0
                      else (2.0 * k * bbs[i]) / bbm[i])
        feat[i, 8] = volz[i]
        feat[i, 9] = a[i] / close[i] if close[i] > 0.0 else EMPTY

    if n_features < 20:
        return feat
    if times is None:
        raise ValueError("Der zweite Satz braucht times (Epoch-Sekunden je Bar)")

    logc = np.where(close > 0.0, np.log(np.where(close > 0.0, close, 1.0)), EMPTY)
    lr = np.full(n, EMPTY)
    for i in range(1, n):
        if not np.isnan(logc[i]) and not np.isnan(logc[i - 1]):
            lr[i] = logc[i] - logc[i - 1]

    vol_mid = rolling_std(lr, periods["ret_mid"])
    vol_long_r = rolling_std(lr, periods["ret_long"])
    vol_kurz = rolling_std(lr, periods["vol_short"])
    vol_lang = rolling_std(lr, periods["vol_long"])
    slope = linreg_slope(close, periods["trend_slope"])
    atr_sma = sma(a, periods["atr_regime"])
    hoch = rolling_max(high, periods["range_pos"])
    tief = rolling_min(low, periods["range_pos"])

    for i in range(1, n):
        if np.isnan(a[i]) or a[i] <= 0.0:
            continue
        a2 = a[i]

        if (i >= periods["ret_mid"] and not np.isnan(logc[i])
                and not np.isnan(logc[i - periods["ret_mid"]])
                and not np.isnan(vol_mid[i])):
            vv = vol_mid[i] * np.sqrt(float(periods["ret_mid"]))
            if vv > 0.0:
                feat[i, 10] = (logc[i] - logc[i - periods["ret_mid"]]) / vv
        if (i >= periods["ret_long"] and not np.isnan(logc[i])
                and not np.isnan(logc[i - periods["ret_long"]])
                and not np.isnan(vol_long_r[i])):
            vv = vol_long_r[i] * np.sqrt(float(periods["ret_long"]))
            if vv > 0.0:
                feat[i, 11] = (logc[i] - logc[i - periods["ret_long"]]) / vv

        feat[i, 12] = EMPTY if np.isnan(slope[i]) else slope[i] / a2

        if (not np.isnan(vol_kurz[i]) and not np.isnan(vol_lang[i])
                and vol_lang[i] > 0.0):
            verh = vol_kurz[i] / vol_lang[i]
            if verh > 0.0:
                feat[i, 13] = np.log(verh)

        if not np.isnan(atr_sma[i]) and atr_sma[i] > 0.0:
            verh = a2 / atr_sma[i]
            if verh > 0.0:
                feat[i, 14] = np.log(verh)

        if not np.isnan(hoch[i]) and not np.isnan(tief[i]):
            spanne = hoch[i] - tief[i]
            feat[i, 15] = ((close[i] - tief[i]) / spanne - 0.5
                           if spanne > 0.0 else 0.0)

        # MQL5 zaehlt day_of_week ab Sonntag, pandas ab Montag: (dow + 6) % 7.
        sek = int(times[i])
        tage, rest = divmod(sek, 86400)
        stunde = rest // 3600 + (rest % 3600) // 60 / 60.0
        dow_mql5 = (tage + 4) % 7
        tag = float((dow_mql5 + 6) % 7)
        feat[i, 16] = np.sin(2.0 * np.pi * stunde / 24.0)
        feat[i, 17] = np.cos(2.0 * np.pi * stunde / 24.0)
        feat[i, 18] = np.sin(2.0 * np.pi * tag / 7.0)
        feat[i, 19] = np.cos(2.0 * np.pi * tag / 7.0)
    return feat


def scale_row(row, center, scale, clip_sigma):
    """Wie RLScaleRow: zentrieren, teilen, dann begrenzen."""
    out = np.empty(len(row))
    for k in range(len(row)):
        s = 1.0 if scale[k] == 0.0 else scale[k]
        v = (row[k] - center[k]) / s
        if clip_sigma and clip_sigma > 0.0:
            v = min(max(v, -clip_sigma), clip_sigma)
        out[k] = v
    return out


def build_observation(feat, end_bar, window, center, scale, clip_sigma,
                      position, bars_norm, dd_norm):
    """Wie RLBuildObservation. Gibt None zurueck, wenn eine Bar unvollstaendig ist."""
    n = feat.shape[0]
    if end_bar < window - 1 or end_bar >= n:
        return None
    parts = []
    for bar in range(end_bar - window + 1, end_bar + 1):
        row = feat[bar]
        if np.any(np.isnan(row)):
            return None
        parts.append(scale_row(row, center, scale, clip_sigma))
    obs = np.concatenate(parts + [np.array([position, bars_norm, dd_norm])])
    return obs.astype(np.float32)
