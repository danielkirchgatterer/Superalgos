"""Feature-Pipeline: preisunabhaengig, normalisiert, kausal.

Harte Regeln, die hier durchgesetzt werden:

1. Jedes Feature von Bar ``t`` nutzt ausschliesslich Daten bis einschliesslich
   Close(t). Der Handel erfolgt erst auf Open(t+1) - das setzt das
   Environment um, nicht dieses Modul.
2. Kein Feature enthaelt ein absolutes Preisniveau. Alles ist entweder ein
   Log-Return, ein ATR-normalisiertes Verhaeltnis oder ein beschraenkter
   Oszillator. Damit bleibt das Modell ueber Preisregime hinweg anwendbar
   (BTC bei 4.000 und bei 90.000 erzeugen vergleichbare Eingaben).
3. Die Spaltenreihenfolge ist fix und wird mit dem Modell exportiert. Sie ist
   Teil des ONNX-Vertrags: der MQL5-EA muss die Features in genau dieser
   Reihenfolge fuellen.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import FeatureSetCfg, ResolvedFeatures

#: Kanonische Reihenfolge aller moeglichen Features. Aktiv sind nur die in
#: ``features.set`` eingeschalteten; die Reihenfolge bleibt aber immer diese.
FEATURE_ORDER: tuple[str, ...] = (
    "log_return",
    "atr_range",
    "atr_body",
    "atr_close_dist",
    "rsi_centered",
    "macd_atr",
    "macd_hist_atr",
    "bb_width",
    "volume_z",
    "atr_rel",
    # Zweiter Satz. Begruendung in docs/RESULTS.md: der erste Satz sieht nur
    # kurzfristige Preisdynamik und erkennt auch ohne Kosten keine
    # Buy-and-Hold-ueberlegene Richtung. Diese hier bringen laengere
    # Horizonte, das Volatilitaetsregime, die Lage in der Spanne und die
    # Tageszeit dazu -- alles kausal und in MQL5 reproduzierbar.
    "ret_mid",
    "ret_long",
    "trend_slope",
    "vol_ratio",
    "atr_regime",
    "range_pos",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)

#: Zuordnung Feature-Spalte -> Schalter in ``features.set``
_FEATURE_SWITCH: dict[str, str] = {
    "ret_mid": "returns_multibar",
    "ret_long": "returns_multibar",
    "trend_slope": "trend_slope",
    "vol_ratio": "vol_ratio",
    "atr_regime": "atr_regime",
    "range_pos": "range_position",
    "hour_sin": "time_of_day",
    "hour_cos": "time_of_day",
    "dow_sin": "day_of_week",
    "dow_cos": "day_of_week",
    "log_return": "log_return",
    "atr_range": "atr_normalized_range",
    "atr_body": "atr_normalized_body",
    "atr_close_dist": "atr_normalized_close_dist",
    "rsi_centered": "rsi",
    "macd_atr": "macd",
    "macd_hist_atr": "macd",
    "bb_width": "bollinger_width",
    "volume_z": "volume_zscore",
    "atr_rel": "atr_relative",
}


def active_features(feature_set: FeatureSetCfg) -> list[str]:
    """Aktive Feature-Spalten in kanonischer Reihenfolge."""
    return [f for f in FEATURE_ORDER if getattr(feature_set, _FEATURE_SWITCH[f])]


# Schalter des ersten und zweiten Satzes, getrennt. Vorher stand diese Liste
# in drei Skripten und zwei Testdateien; weicht eine Kopie ab, vergleichen
# Skripte stillschweigend verschiedene Saetze.
V1_SWITCHES: tuple[str, ...] = tuple(dict.fromkeys(
    _FEATURE_SWITCH[f] for f in FEATURE_ORDER[:10]
))
V2_SWITCHES: tuple[str, ...] = tuple(dict.fromkeys(
    _FEATURE_SWITCH[f] for f in FEATURE_ORDER[10:]
))


def feature_set_override(name: str) -> dict:
    """``features.set`` fuer die Skript-Option ``--features``.

    ``v1`` laesst die Config unberuehrt (leeres dict), ``beide`` schaltet den
    zweiten Satz dazu, ``v2`` schaltet den ersten ab. Letzteres dient der
    Ablation: der Walk-Forward hat gezeigt, dass der zweite Satz den Befund
    traegt, und das laesst sich nur so nachrechnen.
    """
    if name == "v1":
        return {}
    satz = {s: True for s in V2_SWITCHES}
    if name == "v2":
        satz.update({s: False for s in V1_SWITCHES})
    elif name != "beide":
        raise ValueError(f"Unbekannter Merkmalssatz: {name!r}")
    return {"set": satz}


def compute_features(
    df: pd.DataFrame,
    res: ResolvedFeatures,
    feature_set: FeatureSetCfg,
) -> pd.DataFrame:
    """Feature-Matrix berechnen.

    Rueckgabe hat denselben Index wie ``df``; die ersten
    ``res.warmup_bars`` Zeilen enthalten NaN und werden von
    :func:`valid_mask` ausgeschlossen. Es wird NICHT gefuellt - ein
    gefuellter Warmup wuerde dem Agenten Zahlen zeigen, die der EA live nie
    sehen kann.
    """
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Spalten fehlen: {sorted(missing)}")

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    atr = ind.atr(h, l, c, res.atr)
    # ATR == 0 kommt bei voellig flachen Bars vor -> NaN statt Division durch 0.
    atr_safe = np.where(atr > 0.0, atr, np.nan)

    out: dict[str, np.ndarray] = {}
    wanted = set(active_features(feature_set))

    if "log_return" in wanted:
        prev = np.concatenate(([np.nan], c[:-1]))
        out["log_return"] = np.log(c / prev)
    if "atr_range" in wanted:
        out["atr_range"] = (h - l) / atr_safe
    if "atr_body" in wanted:
        out["atr_body"] = (c - o) / atr_safe
    if "atr_close_dist" in wanted:
        out["atr_close_dist"] = (c - ind.sma(c, res.sma_dist)) / atr_safe
    if "rsi_centered" in wanted:
        out["rsi_centered"] = ind.rsi(c, res.rsi) / 100.0 - 0.5
    if "macd_atr" in wanted or "macd_hist_atr" in wanted:
        line, signal = ind.macd(c, res.macd_fast, res.macd_slow, res.macd_signal)
        if "macd_atr" in wanted:
            out["macd_atr"] = line / atr_safe
        if "macd_hist_atr" in wanted:
            out["macd_hist_atr"] = (line - signal) / atr_safe
    if "bb_width" in wanted:
        lower, mid, upper = ind.bollinger(c, res.bollinger, res.bollinger_std)
        out["bb_width"] = (upper - lower) / np.where(mid > 0.0, mid, np.nan)
    if "volume_z" in wanted:
        out["volume_z"] = ind.rolling_zscore(v, res.volume_z)
    if "atr_rel" in wanted:
        out["atr_rel"] = atr / np.where(c > 0.0, c, np.nan)

    # ---------------------------------------------------------- zweiter Satz
    log_c = np.log(np.where(c > 0.0, c, np.nan))
    lr = np.concatenate(([np.nan], np.diff(log_c)))

    if "ret_mid" in wanted or "ret_long" in wanted:
        # Mehrbar-Returns, normiert auf die Volatilitaet derselben Laenge.
        # Ohne die Normierung haengt der Wert am Volatilitaetsniveau und ist
        # zwischen 2019 und 2025 nicht vergleichbar.
        for name, periode in (("ret_mid", res.ret_mid),
                              ("ret_long", res.ret_long)):
            if name not in wanted:
                continue
            verschoben = np.concatenate(
                (np.full(periode, np.nan), log_c[:-periode])
            ) if periode < len(log_c) else np.full(len(log_c), np.nan)
            roh = log_c - verschoben
            vol = ind.realized_vol(lr, periode) * np.sqrt(periode)
            out[name] = roh / np.where(vol > 0.0, vol, np.nan)

    if "trend_slope" in wanted:
        # Steigung der Regressionsgerade durch die Schlusskurse, in ATR je
        # Bar. So ist sie ueber Kursniveaus und Volatilitaetsregime hinweg
        # vergleichbar.
        out["trend_slope"] = ind.linreg_slope(c, res.trend_slope) / atr_safe

    if "vol_ratio" in wanted:
        # Kurze gegen lange realisierte Volatilitaet: zeigt an, ob der Markt
        # gerade schneller oder ruhiger ist als sonst. Logarithmiert, damit
        # die Groesse symmetrisch um null liegt.
        kurz = ind.realized_vol(lr, res.vol_short)
        lang = ind.realized_vol(lr, res.vol_long)
        verh = kurz / np.where(lang > 0.0, lang, np.nan)
        out["vol_ratio"] = np.log(np.where(verh > 0.0, verh, np.nan))

    if "atr_regime" in wanted:
        lang = ind.sma(atr, res.atr_regime)
        verh = atr / np.where(lang > 0.0, lang, np.nan)
        out["atr_regime"] = np.log(np.where(verh > 0.0, verh, np.nan))

    if "range_pos" in wanted:
        # Lage des Schlusskurses in der Spanne der letzten N Bars, zentriert
        # auf [-0.5, +0.5]. Nahe +0.5 heisst: am oberen Rand der Spanne.
        hoch = ind.rolling_max(h, res.range_pos)
        tief = ind.rolling_min(l, res.range_pos)
        spanne = hoch - tief
        out["range_pos"] = np.where(
            spanne > 0.0, (c - tief) / spanne - 0.5, 0.0
        )
        out["range_pos"] = np.where(np.isfinite(spanne), out["range_pos"], np.nan)

    if any(k in wanted for k in ("hour_sin", "hour_cos", "dow_sin", "dow_cos")):
        # Tageszeit und Wochentag als Sinus/Kosinus-Paar, damit 23:00 und
        # 01:00 benachbart sind und nicht an den Raendern einer Skala liegen.
        # Krypto laeuft durch, hat aber messbare Intraday- und
        # Wochenstruktur. In MQL5 kommt das aus TimeToStruct der Bar.
        idx = df.index
        stunde = idx.hour.to_numpy(dtype=np.float64) + \
            idx.minute.to_numpy(dtype=np.float64) / 60.0
        tag = idx.dayofweek.to_numpy(dtype=np.float64)
        if "hour_sin" in wanted:
            out["hour_sin"] = np.sin(2.0 * np.pi * stunde / 24.0)
        if "hour_cos" in wanted:
            out["hour_cos"] = np.cos(2.0 * np.pi * stunde / 24.0)
        if "dow_sin" in wanted:
            out["dow_sin"] = np.sin(2.0 * np.pi * tag / 7.0)
        if "dow_cos" in wanted:
            out["dow_cos"] = np.cos(2.0 * np.pi * tag / 7.0)

    cols = [f for f in FEATURE_ORDER if f in out]
    feats = pd.DataFrame({k: out[k] for k in cols}, index=df.index)
    feats = feats.replace([np.inf, -np.inf], np.nan)
    # Warmup hart ausblenden: alles vor warmup_bars ist unzuverlaessig,
    # auch wenn einzelne Indikatoren dort schon Zahlen liefern.
    warm = min(res.warmup_bars, len(feats))
    feats.iloc[:warm] = np.nan
    return feats


def valid_mask(feats: pd.DataFrame) -> np.ndarray:
    """True, wo alle Feature-Spalten endlich sind."""
    return np.isfinite(feats.to_numpy(dtype=np.float64)).all(axis=1)


# ------------------------------------------------------------------- Scaler
@dataclass
class FeatureScaler:
    """Normalisierung je Feature-Spalte.

    ``robust``
        Zentrum = Median, Skala = IQR / 1.349 (robuste Sigma-Schaetzung).
        Default, weil Krypto-Returns schwere Raender haben und ein
        Mean/Std-Scaler von einzelnen Flash-Crashes dominiert wird.
    ``standard``
        Zentrum = Mittelwert, Skala = Standardabweichung.

    Wird AUSSCHLIESSLICH auf Trainingsdaten gefittet. ``fit`` schreibt die
    Zeitgrenze der Fit-Daten mit in das Objekt, damit beim Transformieren
    geprueft werden kann, dass keine spaeteren Daten in den Fit eingingen.
    """

    columns: list[str]
    center: np.ndarray
    scale: np.ndarray
    kind: str = "robust"
    clip_sigma: float | None = 5.0
    fit_rows: int = 0
    fit_start: str | None = None
    fit_end: str | None = None

    @classmethod
    def fit(
        cls,
        feats: pd.DataFrame,
        *,
        kind: str = "robust",
        clip_sigma: float | None = 5.0,
    ) -> "FeatureScaler":
        mask = valid_mask(feats)
        if mask.sum() < 2:
            raise ValueError(
                f"Scaler-Fit braucht mindestens 2 gueltige Zeilen, hat {int(mask.sum())}. "
                f"Trainingsfenster ist kuerzer als der Feature-Warmup."
            )
        sub = feats.loc[mask]
        values = sub.to_numpy(dtype=np.float64)
        if kind == "robust":
            center = np.median(values, axis=0)
            q75, q25 = np.percentile(values, [75, 25], axis=0)
            scale = (q75 - q25) / 1.349
        elif kind == "standard":
            center = values.mean(axis=0)
            scale = values.std(axis=0, ddof=0)
        else:
            raise ValueError(f"Scaler-Typ {kind!r} unbekannt. Erlaubt: 'robust', 'standard'.")
        # Konstante Spalten: Skala 1, damit die Spalte zu 0 wird statt zu Inf.
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
        return cls(
            columns=list(feats.columns),
            center=center.astype(np.float64),
            scale=scale.astype(np.float64),
            kind=kind,
            clip_sigma=clip_sigma,
            fit_rows=int(mask.sum()),
            fit_start=str(sub.index[0]),
            fit_end=str(sub.index[-1]),
        )

    def transform(self, feats: pd.DataFrame) -> pd.DataFrame:
        if list(feats.columns) != self.columns:
            raise ValueError(
                f"Spalten weichen vom Fit ab.\n  Fit:   {self.columns}\n  Daten: {list(feats.columns)}"
            )
        z = (feats.to_numpy(dtype=np.float64) - self.center) / self.scale
        if self.clip_sigma is not None:
            z = np.clip(z, -self.clip_sigma, self.clip_sigma)
        return pd.DataFrame(z, index=feats.index, columns=self.columns)

    # -- Persistenz (auch fuer MQL5) ----------------------------------------
    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "clip_sigma": self.clip_sigma,
            "columns": self.columns,
            "center": [float(x) for x in self.center],
            "scale": [float(x) for x in self.scale],
            "fit_rows": self.fit_rows,
            "fit_start": self.fit_start,
            "fit_end": self.fit_end,
        }

    def save_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: str | Path) -> "FeatureScaler":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            columns=list(d["columns"]),
            center=np.asarray(d["center"], dtype=np.float64),
            scale=np.asarray(d["scale"], dtype=np.float64),
            kind=d.get("kind", "robust"),
            clip_sigma=d.get("clip_sigma"),
            fit_rows=int(d.get("fit_rows", 0)),
            fit_start=d.get("fit_start"),
            fit_end=d.get("fit_end"),
        )

    def to_mqh(
        self,
        path: str | Path,
        array_name: str = "ScalerCenter",
        *,
        resolved=None,
        window: int | None = None,
        env=None,
    ) -> Path:
        """Scaler und Perioden als MQL5-Include schreiben.

        Die Perioden gehoeren hierher und nicht in den EA-Quelltext: sie
        muessen zur exportierten Policy passen. Wer sie im EA von Hand
        pflegt, bekommt nach einem Training mit anderer Konfiguration eine
        andere Beobachtung und damit andere Aktionen -- ohne Fehlermeldung.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        center = ", ".join(f"{x:.10g}" for x in self.center)
        scale = ", ".join(f"{x:.10g}" for x in self.scale)
        names = ", ".join(f'"{c}"' for c in self.columns)
        clip = "0.0" if self.clip_sigma is None else f"{self.clip_sigma:.10g}"

        periods = ""
        if resolved is not None:
            periods = f"""
// Perioden der exportierten Policy. Muessen zum Manifest passen.
#define RL_PERIOD_ATR          {resolved.atr}
#define RL_PERIOD_RSI          {resolved.rsi}
#define RL_PERIOD_MACD_FAST    {resolved.macd_fast}
#define RL_PERIOD_MACD_SLOW    {resolved.macd_slow}
#define RL_PERIOD_MACD_SIGNAL  {resolved.macd_signal}
#define RL_PERIOD_BOLLINGER    {resolved.bollinger}
#define RL_BOLLINGER_STD       {resolved.bollinger_std:.10g}
#define RL_PERIOD_SMA_DIST     {resolved.sma_dist}
#define RL_PERIOD_VOLUME_Z     {resolved.volume_z}
// Zweiter Merkmalssatz. Werden nur gelesen, wenn RL_FEATURE_COUNT >= 20.
#define RL_PERIOD_RET_MID      {resolved.ret_mid}
#define RL_PERIOD_RET_LONG     {resolved.ret_long}
#define RL_PERIOD_TREND_SLOPE  {resolved.trend_slope}
#define RL_PERIOD_VOL_SHORT    {resolved.vol_short}
#define RL_PERIOD_VOL_LONG     {resolved.vol_long}
#define RL_PERIOD_ATR_REGIME   {resolved.atr_regime}
#define RL_PERIOD_RANGE_POS    {resolved.range_pos}
#define RL_WARMUP_BARS         {resolved.warmup_bars}
#define RL_WINDOW              {window if window is not None else resolved.window}

// Vorlauf, nach dem der EMA-Startwert keine Rolle mehr spielt. Der EMA hat
// kein endliches Gedaechtnis: Python rechnet den MACD auf der gesamten
// Historie, MQL5 nur auf dem Fenster von CopyRates. Ist dieses Fenster zu
// kurz, weichen MACD-Linie und Histogramm ab -- ohne Fehlermeldung.
// Siehe ResolvedFeatures.ema_convergence_bars und docs/PARITY.md.
#define RL_EMA_WARMUP          {resolved.ema_convergence_bars}
#define RL_BARS_NEEDED         {resolved.mql5_bars_needed}
"""

        limits = ""
        if env is not None:
            # Haltedauer-Grenzen gehoeren zur trainierten Politik, nicht zur
            # Bedienung. Die Mindesthaltedauer ist der Hebel, der die Kosten
            # bremst: wer sie im EA anders setzt als im Training, handelt eine
            # andere Strategie -- und zwar genau die, die im Backtest verloren
            # hat. Der EA prueft seine Eingaben dagegen.
            limits = f"""
#define RL_MIN_HOLDING         {env.min_holding}
#define RL_MAX_HOLDING         {env.max_holding}
"""

        periods = periods + limits if resolved is not None else periods

        body = f"""//+------------------------------------------------------------------+
//| Automatisch erzeugt von rlmt5.features.FeatureScaler.to_mqh      |
//| Fit-Zeitraum: {self.fit_start} .. {self.fit_end}
//| Fit-Zeilen:   {self.fit_rows}   Typ: {self.kind}
//| NICHT MANUELL AENDERN - erneut exportieren statt editieren.      |
//+------------------------------------------------------------------+
#define RL_FEATURE_COUNT {len(self.columns)}
#define RL_CLIP_SIGMA    {clip}
{periods}
const string RLFeatureNames[RL_FEATURE_COUNT] = {{{names}}};
const double {array_name}[RL_FEATURE_COUNT]   = {{{center}}};
const double ScalerScale[RL_FEATURE_COUNT]    = {{{scale}}};
"""
        path.write_text(body, encoding="utf-8")
        return path
