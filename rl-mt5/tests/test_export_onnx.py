"""ONNX-Export: eine Datei, bitnahe Logits, identische Aktionen."""
import json

import numpy as np
import pytest

from rlmt5.config import Config

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tiny_model():
    """Ein winziges PPO-Modell auf einem Dummy-Env, nur fuer den Export."""
    import gymnasium as gym
    from stable_baselines3 import PPO

    class Dummy(gym.Env):
        observation_space = gym.spaces.Box(-10.0, 10.0, (23,), dtype=np.float32)
        action_space = gym.spaces.Discrete(3)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return self.observation_space.sample(), {}

        def step(self, a):
            return self.observation_space.sample(), 0.0, False, False, {}

    return PPO("MlpPolicy", Dummy(), n_steps=64, batch_size=32,
               policy_kwargs=dict(net_arch=[32, 32]), device="cpu", seed=0)


def test_export_is_a_single_file(tiny_model, tmp_path):
    """Keine Nebendatei mit Gewichten.

    Der torch-Exporter legt Gewichte ab einer Schwelle in "<name>.onnx.data".
    MetaTrader laedt nur die genannte Datei, das Modell wuerde erst im
    Strategy Tester ausfallen.
    """
    from rlmt5.export_onnx import assert_single_file, export_policy

    cfg = Config.load().with_overrides({"timeframe": "H1"})
    out = export_policy(tiny_model, cfg, tmp_path / "m.onnx", opset=15, verify=False)
    assert out.exists()
    assert not list(tmp_path.glob("*.data")), (
        f"Nebendateien gefunden: {[p.name for p in tmp_path.glob('*.data')]}"
    )
    weights = assert_single_file(out)
    assert weights > 0


def test_assert_single_file_rejects_external_weights(tiny_model, tmp_path):
    """Die Pruefung muss externe Gewichte auch erkennen."""
    from rlmt5.export_onnx import assert_single_file, export_policy

    cfg = Config.load().with_overrides({"timeframe": "H1"})
    out = export_policy(tiny_model, cfg, tmp_path / "m.onnx", opset=15, verify=False)
    # Kuenstlich nach aussen verlagern.
    model = onnx.load(str(out))
    onnx.save_model(model, str(tmp_path / "ext.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, size_threshold=0)
    with pytest.raises(RuntimeError, match="externe Gewichte"):
        assert_single_file(tmp_path / "ext.onnx")


def test_onnx_matches_pytorch_bitwise_enough(tiny_model, tmp_path):
    from rlmt5.export_onnx import export_policy, verify_onnx

    cfg = Config.load().with_overrides({"timeframe": "H1"})
    out = export_policy(tiny_model, cfg, tmp_path / "m.onnx", opset=15, verify=False)
    diff, mism = verify_onnx(tiny_model, out, n_obs=23, n_samples=256)
    assert diff < 1e-5, f"Logits weichen um {diff:.3g} ab"
    assert mism == 0, f"{mism} abweichende Aktionen"


def test_onnx_input_shape_is_fixed(tiny_model, tmp_path):
    """Feste Form (1, n_obs): MetaTrader fragt immer genau eine Beobachtung ab."""
    from rlmt5.export_onnx import export_policy

    cfg = Config.load().with_overrides({"timeframe": "H1"})
    out = export_policy(tiny_model, cfg, tmp_path / "m.onnx", opset=15, verify=False)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    assert inp.shape == [1, 23], f"erwartet [1, 23], ist {inp.shape}"
    outp = sess.get_outputs()[0]
    assert outp.shape == [1, 3], f"erwartet [1, 3], ist {outp.shape}"


def test_output_is_logits_not_an_action(tiny_model, tmp_path):
    """Der EA braucht drei Logits, damit er einen Mindestabstand fordern kann.

    Ein Export, der schon ``argmax`` enthaelt, gibt nur noch eine Zahl aus
    0, 1, 2 zurueck. Dann kann der EA nicht mehr entscheiden, bei zu
    knapper Lage flach zu bleiben.
    """
    from rlmt5.export_onnx import export_policy

    cfg = Config.load().with_overrides({"timeframe": "H1"})
    out = export_policy(tiny_model, cfg, tmp_path / "m.onnx", opset=15, verify=False)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    rng = np.random.default_rng(0)
    rows = np.vstack([
        sess.run(None, {name: rng.uniform(-5, 5, (1, 23)).astype(np.float32)})[0]
        for _ in range(32)
    ])
    assert rows.shape == (32, 3)
    # Kontinuierliche Werte, nicht nur 0/1/2.
    assert not np.allclose(rows, np.round(rows)), "Ausgabe sieht wie eine Aktion aus"
    # Die Logits muessen sich mit der Beobachtung aendern.
    assert rows.std(axis=0).max() > 1e-6, "Logits reagieren nicht auf die Eingabe"


def test_manifest_contains_what_the_ea_needs(tiny_model, tmp_path, synthetic_h1):
    """Das Manifest muss Perioden, Fenster und Featurereihenfolge nennen."""
    from rlmt5.dataset import build_dataset
    from rlmt5.export_onnx import write_manifest
    from rlmt5.features import FeatureScaler, compute_features

    cfg = Config.load().with_overrides({
        "timeframe": "H1",
        "env": {"episode": {"length": "5d", "min_length": "2d", "min_start_offset": 0}},
    })
    feats = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    sc = FeatureScaler.fit(feats, kind=cfg.features.scaler.kind,
                           clip_sigma=cfg.features.clip.sigma)
    ds = build_dataset(synthetic_h1, cfg, sc)
    man = write_manifest(tiny_model, cfg, ds, tmp_path / "m.onnx", opset=15)

    assert man.window == cfg.resolved.features.window
    assert man.n_features == ds.n_features
    assert man.feature_names == list(ds.feature_names)
    assert man.state_names == ["position", "bars_in_position_norm", "drawdown_norm"]
    assert man.actions == ["short", "flat", "long"]
    assert man.mt5_timeframe == cfg.tf.mt5_timeframe
    for key in ("atr", "rsi", "macd_fast", "macd_slow", "macd_signal",
                "bollinger", "sma_dist", "volume_z"):
        assert key in man.periods, f"{key} fehlt im Manifest"
    assert man.warmup_bars == cfg.resolved.features.warmup_bars

    p = man.to_json(tmp_path / "man.json")
    d = json.loads(p.read_text())
    assert d["n_obs"] == man.n_obs


def test_observation_layout_matches_manifest(synthetic_h1):
    """n_obs = window * n_features + 3, und genau so baut das Env es auch."""
    from rlmt5.dataset import build_dataset
    from rlmt5.env import TradingEnv
    from rlmt5.features import FeatureScaler, compute_features

    cfg = Config.load().with_overrides({
        "timeframe": "H1", "features": {"window": 8},
        "env": {"episode": {"length": "5d", "min_length": "2d", "min_start_offset": 0}},
    })
    feats = compute_features(synthetic_h1, cfg.resolved.features, cfg.features.set)
    sc = FeatureScaler.fit(feats, kind=cfg.features.scaler.kind,
                           clip_sigma=cfg.features.clip.sigma)
    ds = build_dataset(synthetic_h1, cfg, sc)
    env = TradingEnv(ds, cfg, mode="eval")
    obs, _ = env.reset()
    assert obs.shape == (8 * ds.n_features + 3,)
    # Die letzten drei Werte sind der Zustand: flach zu Beginn.
    assert obs[-3] == pytest.approx(0.0), "Position zu Episodenbeginn muss 0 sein"
    assert obs[-2] == pytest.approx(0.0), "Haltedauer zu Episodenbeginn muss 0 sein"
    assert obs[-1] == pytest.approx(0.0), "Drawdown zu Episodenbeginn muss 0 sein"
