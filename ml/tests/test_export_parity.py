"""Pure-NumPy JSON-export parity (Phase 3.5 generic over models/*.json).

For every models/*.json whose obs_dim matches the CURRENT env frame
(58 discrete / 55 continuous: 18x3 base stack + unstacked prev encoding): collect 1000 real env observations
(mode-matched to the model's action_type, from the first available
canonical split -- v35 val preferred, then Phase-3 val/train), compute raw
outputs with pure NumPy in float32, compare vs SB3 actor in PyTorch float32.
Assert max_abs_diff < 1e-6 and 100% action agreement.
Stale Phase-3 exports (obs_dim 650 etc.) are SKIPPED with an explicit
reason until the primary agent re-exports Phase-3.5 models; after
re-export the same test runs the full comparison with no code change.
Zero PyTorch/SB3 dependency in the NumPy forward path itself.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "env"))
from gym_env import BackfillSchedulingEnv  # noqa: E402

MODELS = sorted((ROOT / "models").glob("*.json"))
ENV_DIM = {"discrete": 18 * 3 + 4, "continuous": 18 * 3 + 1}
CANDIDATE_SPLITS = [
    ROOT / "data" / "traces" / "v35_val_N6_derated",
    ROOT / "data" / "traces" / "v35_val_N6_faulty",
    ROOT / "data" / "traces" / "v1_v2_val_nominal",
    ROOT / "data" / "traces" / "v1_v2_val_stress",
    ROOT / "data" / "traces" / "v1_v2_train_nominal",
]


def numpy_forward(doc, obs_f32):
    w = doc["weights"]
    W0 = np.asarray(w["W0"], dtype=np.float32); b0 = np.asarray(w["b0"], dtype=np.float32)
    W1 = np.asarray(w["W1"], dtype=np.float32); b1 = np.asarray(w["b1"], dtype=np.float32)
    Wo = np.asarray(w["W_out"], dtype=np.float32); bo = np.asarray(w["b_out"], dtype=np.float32)
    h = np.tanh(obs_f32 @ W0.T + b0)
    h = np.tanh(h @ W1.T + b1)
    return h @ Wo.T + bo


def _first_episodes():
    for split in CANDIDATE_SPLITS:
        if not split.is_dir():
            continue
        eps = sorted(str(p) for p in split.glob("ep*") if p.is_dir()) or \
            sorted(str(p) for p in split.glob("c*_ep*") if p.is_dir())
        if eps:
            return eps[:2]
    raise FileNotFoundError("no canonical episodes found for export-parity obs collection")


def collect_env_obs(n_target=1000, action_type="discrete"):
    mode = "discrete_meta" if action_type == "discrete" else "continuous_rate"
    obs_list = []
    rng = np.random.default_rng(0)
    for ep in _first_episodes():
        env = BackfillSchedulingEnv(episode_dir=ep, mode=mode, macro_k=10)
        obs, _ = env.reset(seed=0)
        done = False
        while not done and len(obs_list) < n_target:
            obs_list.append(obs.copy())
            if action_type == "discrete":
                act = int(rng.integers(0, 4))
            else:
                act = np.array([rng.random()], dtype=np.float32)
            obs, _, term, trunc, _ = env.step(act)
            done = term or trunc
        if len(obs_list) >= n_target:
            break
    return np.asarray(obs_list[:n_target], dtype=np.float32)


@pytest.mark.parametrize("model_path", MODELS, ids=[p.stem for p in MODELS])
def test_export_parity(model_path):
    doc = json.loads(model_path.read_text())
    action_type = doc.get("action_type", "discrete")
    current_dim = ENV_DIM.get(action_type)
    if current_dim is None or int(doc.get("obs_dim", -1)) != current_dim:
        pytest.skip(
            f"stale export {model_path.name}: obs_dim={doc.get('obs_dim')} != current env dim "
            f"{current_dim} for action_type={action_type}; awaiting Phase-4 re-export by primary")
    run_dir = ROOT / "results" / "rl" / doc["source_run"]
    model = PPO.load(str(run_dir / f"{doc['weights_file']}"), device="cpu")
    pol = model.policy
    obs = collect_env_obs(1000, action_type=action_type)
    assert obs.shape[0] == 1000 and obs.shape[1] == doc["obs_dim"]
    with torch.no_grad():
        ot = torch.from_numpy(obs)
        latent = pol.mlp_extractor.forward_actor(ot)
        ref = pol.action_net(latent).cpu().numpy().astype(np.float32)
    got = numpy_forward(doc, obs)
    diff = float(np.max(np.abs(got - ref)))
    print(f"[export-parity] {doc['model_id']} max_abs_diff={diff:.3e}")
    assert diff < 1e-6, f"{doc['model_id']}: max_abs_diff {diff:.3e} >= 1e-6"
    if doc["action_type"] == "discrete":
        agree = float(np.mean(np.argmax(got, axis=1) == np.argmax(ref, axis=1)))
        assert agree == 1.0, f"{doc['model_id']}: action agreement {agree}"
    else:
        a_got = np.clip(got, 0.0, 1.0); a_ref = np.clip(ref, 0.0, 1.0)
        assert float(np.max(np.abs(a_got - a_ref))) < 1e-6