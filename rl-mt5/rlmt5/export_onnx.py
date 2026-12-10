"""Policy als ONNX exportieren, fuer MetaTrader 5.

Exportiert wird nur der deterministische Entscheidungsweg:

    Beobachtung (1, n_obs) float32  ->  Logits (1, 3) float32

Die Wertfunktion und die Verteilung bleiben draussen -- im Handel wird
ausschliesslich ``argmax`` ueber die Logits gebraucht. Dass das Netz Logits
und nicht gleich die Aktion liefert, ist Absicht: der EA kann damit einen
Mindestabstand zwischen der besten und der zweitbesten Aktion verlangen und
sonst flach bleiben. Eine ONNX-Datei, die nur eine Zahl zurueckgibt, erlaubt
das nicht mehr.

Zur Beobachtung: ``TradingEnv`` legt ``window * n_features`` skalierte
Featurewerte hintereinander und haengt drei Zustandswerte an (Position,
normierte Haltedauer, normierter Drawdown). Genau diese Reihenfolge muss der
EA nachbauen; ``FeatureScaler.to_mqh`` und ``write_manifest`` liefern dafuer
die Konstanten.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class ExportManifest:
    """Alles, was der EA braucht, um dieselbe Beobachtung zu bauen."""

    model_file: str
    timeframe: str
    mt5_timeframe: str
    symbol: str
    mt5_symbol: str
    n_obs: int
    n_features: int
    window: int
    feature_names: list[str]
    state_names: list[str]
    opset: int
    clip_sigma: float | None
    obs_limit: float
    periods: dict
    warmup_bars: int
    cost_profile: str
    fingerprint: str
    reward_kind: str
    max_holding_bars: int
    max_drawdown_stop: float
    lot: float
    actions: list[str]
    parity_tolerance: float

    def to_json(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path


class _LogitPolicy:
    """Haelt die Teile der SB3-Policy, die fuer die Entscheidung noetig sind."""

    def __init__(self, policy):
        import torch.nn as nn

        class Wrapper(nn.Module):
            def __init__(self, pol):
                super().__init__()
                self.extractor = pol.features_extractor
                self.mlp = pol.mlp_extractor
                self.action_net = pol.action_net

            def forward(self, obs):
                feats = self.extractor(obs)
                latent_pi, _ = self.mlp(feats)
                return self.action_net(latent_pi)

        self.module = Wrapper(policy).eval()


#: Features, die ``mql5/Include/RLFeatures.mqh`` berechnen kann, in der
#: Reihenfolge von ``features.FEATURE_ORDER``. Wer hier etwas eintraegt, ohne
#: die MQL5-Seite zu schreiben, baut einen EA, der eine andere Beobachtung
#: bildet als Python -- lautlos.
# Die Reihenfolge, in der mql5/Include/RLFeatures.mqh seine Werte ablegt.
# Sie muss Zeichen fuer Zeichen zu rlmt5.features.FEATURE_ORDER passen; der
# Test unten haelt beide aneinander, damit eine Erweiterung auf einer Seite
# nicht stillschweigend eine andere Beobachtung bildet.
#
# Die Features 10-19 (zweiter Satz) liegen in RLFeatures.mqh im Block
# ``if(RL_FEATURE_COUNT >= 20)``. hour_* und dow_* lesen den Zeitstempel der
# Bar: in Python die UTC-Indexzeit, in MQL5 ``rates[].time``, also
# Serverzeit. Weicht die Serverzeit des Brokers von UTC ab, verschieben sich
# genau diese vier Werte -- siehe docs/PARITY.md.
MQL5_FEATURE_ORDER: tuple[str, ...] = (
    "log_return", "atr_range", "atr_body", "atr_close_dist", "rsi_centered",
    "macd_atr", "macd_hist_atr", "bb_width", "volume_z", "atr_rel",
    "ret_mid", "ret_long", "trend_slope", "vol_ratio", "atr_regime",
    "range_pos", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
)
MQL5_SUPPORTED_FEATURES: frozenset[str] = frozenset(MQL5_FEATURE_ORDER)


def assert_features_portable(columns) -> None:
    """Abbrechen, wenn ein aktives Feature in MQL5 nicht existiert.

    Der Export ist der Punkt, an dem Python und MQL5 sich treffen. Ein
    Feature, das nur Python kennt, faellt sonst erst im Strategy Tester auf
    -- oder nie, weil der EA einfach andere Zahlen in dieselbe Policy
    schiebt und plausibel aussehende Aktionen liefert.
    """
    fehlend = [c for c in columns if c not in MQL5_SUPPORTED_FEATURES]
    if not fehlend:
        return
    raise ValueError(
        "Diese Features sind in mql5/Include/RLFeatures.mqh nicht "
        f"implementiert: {', '.join(fehlend)}.\n"
        "Ein Export waere damit nicht paritaetsfaehig: der EA wuerde eine "
        "andere Beobachtung bilden als Python, ohne Fehlermeldung.\n"
        "Entweder die MQL5-Seite nachziehen und den Namen in "
        "MQL5_SUPPORTED_FEATURES eintragen, oder diese Features in der "
        "Config abschalten."
    )


def export_policy(
    model,
    cfg,
    out_path: Path | str,
    *,
    opset: int = 15,
    verify: bool = True,
) -> Path:
    """Die Policy als ONNX schreiben und gegen PyTorch nachrechnen."""
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_obs = int(np.prod(model.observation_space.shape))
    wrapper = _LogitPolicy(model.policy).module
    dummy = torch.zeros((1, n_obs), dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            wrapper, dummy, str(out_path),
            input_names=["obs"], output_names=["logits"],
            opset_version=opset,
            # Feste Stapelgroesse 1: MetaTrader fragt immer eine Beobachtung
            # ab, und eine feste Form erspart im EA die Formangabe zur Laufzeit.
            dynamic_axes=None,
            do_constant_folding=True,
        )
    # Der torch-Exporter legt Gewichte ab einer Groessenschwelle in eine
    # Nebendatei "<name>.onnx.data" ("external data"). onnxruntime findet sie
    # lokal, MetaTrader laedt aber nur die genannte Datei: dort faellt das
    # Modell beim Laden aus. Darum alles in eine Datei zusammenziehen.
    _inline_external_data(out_path)
    log.info("ONNX geschrieben: %s (%.1f KB, eine Datei)",
             out_path, out_path.stat().st_size / 1024)

    if verify:
        max_diff, n_mismatch = verify_onnx(model, out_path, n_obs=n_obs)
        if max_diff > 1e-5 or n_mismatch:
            raise RuntimeError(
                f"ONNX weicht von PyTorch ab: max {max_diff:.3g}, "
                f"{n_mismatch} abweichende Aktionen."
            )
        log.info("ONNX gegen PyTorch geprueft: max. Abweichung %.3g, "
                 "0 abweichende Aktionen.", max_diff)
    return out_path


def _inline_external_data(onnx_path: Path) -> None:
    """Gewichte aus Nebendateien in die Modelldatei holen.

    MetaTrader 5 laedt genau die Datei, die ``OnnxCreate`` nennt. Liegen die
    Gewichte daneben, laedt das Modell nicht -- und zwar erst im Tester, nicht
    beim Export. Nach dieser Funktion enthaelt die .onnx alles.
    """
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=True)
    extern = [t.name for t in model.graph.initializer
              if t.HasField("data_location") and t.data_location == onnx.TensorProto.EXTERNAL]
    # load_external_data=True hat die Daten schon im Speicher; beim Speichern
    # ohne external data landen sie in der Datei selbst.
    for t in model.graph.initializer:
        t.ClearField("external_data")
        t.data_location = onnx.TensorProto.DEFAULT
    onnx.save_model(model, str(onnx_path), save_as_external_data=False)
    # Nebendateien entfernen, damit niemand sie fuer noetig haelt.
    for leftover in onnx_path.parent.glob(onnx_path.name + ".data"):
        leftover.unlink()
    for name in extern:
        cand = onnx_path.parent / name
        if cand.exists() and cand.is_file():
            cand.unlink()


def assert_single_file(onnx_path: Path | str) -> int:
    """Pruefen, dass das Modell ohne Nebendateien laedt. Gibt die Groesse zurueck."""
    import onnx

    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path), load_external_data=False)
    extern = [t.name for t in model.graph.initializer
              if t.HasField("data_location") and t.data_location == onnx.TensorProto.EXTERNAL]
    if extern:
        raise RuntimeError(
            f"{onnx_path.name} verweist auf externe Gewichte ({', '.join(extern[:3])}). "
            f"MetaTrader laedt nur die genannte Datei - das Modell wuerde erst im "
            f"Tester ausfallen."
        )
    inits = sum(len(t.raw_data) for t in model.graph.initializer)
    if inits == 0:
        raise RuntimeError(f"{onnx_path.name} enthaelt keine Gewichte.")
    return inits


def verify_onnx(model, onnx_path: Path | str, *, n_obs: int,
                n_samples: int = 512, seed: int = 0) -> tuple[float, int]:
    """Logits und Aktionen von ONNX und PyTorch vergleichen."""
    import onnxruntime as ort
    import torch

    rng = np.random.default_rng(seed)
    low = float(model.observation_space.low.min())
    high = float(model.observation_space.high.max())
    obs = rng.uniform(low, high, size=(n_samples, n_obs)).astype(np.float32)

    wrapper = _LogitPolicy(model.policy).module
    with torch.no_grad():
        ref = wrapper(torch.from_numpy(obs)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    got = np.vstack([
        sess.run(None, {name: obs[i:i + 1]})[0] for i in range(n_samples)
    ])

    max_diff = float(np.max(np.abs(ref - got)))
    n_mismatch = int(np.sum(ref.argmax(axis=1) != got.argmax(axis=1)))
    return max_diff, n_mismatch


def reference_vectors(
    model, dataset, cfg, *, n: int = 64, seed: int = 0
) -> list[dict]:
    """Beobachtungen und Aktionen auf echten Bars, als Paritaetsvorlage.

    Diese Vektoren sind der Pruefstein fuer den EA: er muss aus denselben
    Bars dieselbe Beobachtung und dieselbe Aktion erzeugen. Ohne sie ist
    "der EA rechnet dieselben Features" eine Behauptung.
    """
    from .env import TradingEnv

    env = TradingEnv(dataset, cfg, mode="eval")
    obs, _ = env.reset()
    out: list[dict] = []
    while len(out) < n:
        bar = env.i
        action, _ = model.predict(obs, deterministic=True)
        out.append({
            "bar_index": int(bar),
            "time": str(dataset.index[bar]),
            "open": float(dataset.open_[bar]),
            "high": float(dataset.high[bar]),
            "low": float(dataset.low[bar]),
            "close": float(dataset.close[bar]),
            "atr": float(dataset.atr[bar]),
            "observation": [round(float(x), 8) for x in np.asarray(obs).ravel()],
            "action": int(action),
        })
        obs, _, term, trunc, _ = env.step(int(action))
        if term or trunc:
            break
    return out


def write_parity_csv(
    df, refs: list[dict], out_bars: Path, out_expect: Path, *,
    index_offset: int, lookback: int | None = None, resolved=None,
) -> tuple[Path, Path]:
    """Referenzdaten als CSV, damit MQL5 sie ohne JSON-Parser liest.

    Zwei Dateien, weil der Paritaetstest im Strategy Tester auf BROKERBARS
    laeuft. Deren Kurse weichen von Binance ab -- ein Test, der die Bars aus
    dem Chart nimmt, wuerde also Datenunterschiede messen und nicht die
    Formel. Darum liefert ``<name>.bars.csv`` genau die Bars mit, auf denen
    Python gerechnet hat, inklusive Volumen (``volume_z`` braucht es).

    ``<name>.expect.csv`` enthaelt je Referenzbar die erwartete Beobachtung
    und Aktion, mit Zeilennummern bezogen auf ``bars.csv``. Weicht der EA ab,
    liegt es an der Formel, nicht an den Daten.

    ``index_offset`` ist der Index der ersten Dataset-Bar im ``df``, damit die
    Bar-Indizes der Referenzvektoren richtig umgerechnet werden.

    ``lookback`` ist die Zahl der Bars, die vor der ersten Referenzbar
    mitgeliefert werden. Wird ``resolved`` uebergeben, wird der Wert gegen
    ``mql5_bars_needed`` geprueft und notfalls angehoben. Das ist kein
    Komfort, sondern eine Lehre aus einem Fehlschlag: mit 168 Bars Vorlauf
    rissen 51 von 500 Beobachtungen die Paritaetsschwelle, weil der EMA im
    MACD kein endliches Gedaechtnis hat und Python auf der ganzen Historie
    rechnet. Ein zu kurzer Vorlauf misst dann den Abschnitt der Reihe und
    nicht die Formel.
    """
    out_bars.parent.mkdir(parents=True, exist_ok=True)
    if not refs:
        raise ValueError("Keine Referenzvektoren.")

    if resolved is not None:
        # Fenster als Sicherheitsmarge: RLBuildObservation prueft gegen
        # RL_BARS_NEEDED, und das soll nicht auf Kante stehen.
        minimum = resolved.mql5_bars_needed + resolved.window
        if lookback is None or lookback < minimum:
            lookback = minimum
    if lookback is None:
        raise ValueError("lookback oder resolved muss angegeben werden.")

    erste = min(int(r["bar_index"]) for r in refs) + index_offset
    letzte = max(int(r["bar_index"]) for r in refs) + index_offset
    lo = erste - lookback
    if lo < 0:
        raise ValueError(
            f"Nur {erste} Bars vor der ersten Referenzbar verfuegbar, "
            f"benoetigt werden {lookback}. Ein stillschweigend gekuerzter "
            f"Vorlauf wuerde Abweichungen im MACD erzeugen, die wie ein "
            f"Formelfehler aussehen."
        )

    sub = df.iloc[lo:letzte + 1]
    zeilen = ["time;open;high;low;close;volume"]
    for t, row in sub.iterrows():
        zeilen.append(
            f"{t:%Y.%m.%d %H:%M};{row['open']:.10g};{row['high']:.10g};"
            f"{row['low']:.10g};{row['close']:.10g};{row['volume']:.10g}"
        )
    out_bars.write_text("\n".join(zeilen) + "\n", encoding="utf-8")

    n_obs = len(refs[0]["observation"])
    zeilen = ["row;action;" + ";".join(f"obs{k}" for k in range(n_obs))]
    for r in refs:
        row = int(r["bar_index"]) + index_offset - lo
        werte = ";".join(f"{x:.10g}" for x in r["observation"])
        zeilen.append(f"{row};{int(r['action'])};{werte}")
    out_expect.write_text("\n".join(zeilen) + "\n", encoding="utf-8")
    return out_bars, out_expect


def write_manifest(model, cfg, dataset, onnx_path: Path | str, *,
                   opset: int = 15) -> ExportManifest:
    res = cfg.resolved
    f = res.features
    return ExportManifest(
        model_file=Path(onnx_path).name,
        timeframe=cfg.timeframe,
        mt5_timeframe=cfg.tf.mt5_timeframe,
        symbol=cfg.data.symbol,
        mt5_symbol=cfg.data.mt5_symbol,
        n_obs=int(np.prod(model.observation_space.shape)),
        n_features=int(dataset.n_features),
        window=int(f.window),
        feature_names=list(dataset.feature_names),
        state_names=["position", "bars_in_position_norm", "drawdown_norm"],
        opset=opset,
        clip_sigma=float(cfg.features.clip.sigma) if cfg.features.clip.enabled else None,
        obs_limit=10.0,
        # Alle Perioden, die RLFeatures.mqh liest -- auch die des zweiten
        # Satzes. Das Manifest ist das Dokument, aus dem ein Mensch den
        # Export nachbaut; eine Periode, die hier fehlt, fehlt ihm auch.
        periods={
            "atr": f.atr, "rsi": f.rsi, "macd_fast": f.macd_fast,
            "macd_slow": f.macd_slow, "macd_signal": f.macd_signal,
            "bollinger": f.bollinger, "sma_dist": f.sma_dist,
            "volume_z": f.volume_z,
            "ret_mid": f.ret_mid, "ret_long": f.ret_long,
            "trend_slope": f.trend_slope, "vol_short": f.vol_short,
            "vol_long": f.vol_long, "atr_regime": f.atr_regime,
            "range_pos": f.range_pos,
            "ema_convergence": f.ema_convergence_bars,
            "bars_needed": f.mql5_bars_needed,
        },
        warmup_bars=int(f.warmup_bars),
        cost_profile=cfg.costs.profile,
        fingerprint=cfg.fingerprint(),
        reward_kind=cfg.reward.kind,
        max_holding_bars=int(res.env.max_holding),
        max_drawdown_stop=float(cfg.env.limits.max_drawdown_stop),
        lot=float(cfg.env.position_size.lot),
        actions=["short", "flat", "long"],
        parity_tolerance=float(cfg.export.parity.tolerance_feature),
    )
