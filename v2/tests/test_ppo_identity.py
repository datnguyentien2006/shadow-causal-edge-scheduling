"""Zero-step LogP identity test for the recurrent PPO trainer.

Collects ONE real rollout (E=4, T=64, seq_len=32, mixed N in [4, 24], with
mid-rollout episode resets), then re-evaluates every chunk through the exact
same forward path the PPO update uses - with NO optimizer step - and asserts:
    max|new_logp - old_logp| < 1e-5
    approx_kl < 1e-9
    clipfrac == 0.0
    max|new_values - old_values| < 1e-5

Run: python v2/tests/test_ppo_identity.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "gen"))
sys.path.insert(0, str(ROOT / "v2" / "models"))
sys.path.insert(0, str(ROOT / "v2" / "eval"))
sys.path.insert(0, str(ROOT / "v2" / "train"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from train_recurrent_ppo import (N_MAX, PPONet, collect_rollout,  # noqa: E402
                                 dist_logp_ent)
from vec_edge_env import VecEdgeEnv  # noqa: E402
from procedural_gen import ProceduralEnvGen  # noqa: E402


def eval_chunks(net, ro, seq_len):
    """Re-evaluate stored chunks exactly like the PPO update forward pass."""
    T, E = ro.T, ro.E
    lp_out = np.zeros((T, E))
    val_out = np.zeros((T, E))
    for t0 in range(0, T, seq_len):
        for e in range(E):
            h = torch.from_numpy(ro.H_INIT[t0 // seq_len, e:e + 1].copy())
            for t in range(t0, min(t0 + seq_len, T)):
                done_m = 1.0 - ro.DON[t - 1, e] if t > 0 else 1.0
                h = h * done_m
                g_t = torch.from_numpy(ro.G[t, e:e + 1])
                x_t = torch.from_numpy(ro.X[t, e:e + 1])
                m_t = torch.from_numpy(ro.MASK[t, e:e + 1])
                out = net(g_t, x_t, m_t, h)
                h = out["h"]
                lp, _ = dist_logp_ent(net, out["delta_rb"], out["delta_n"], out["delta_b"],
                                      torch.from_numpy(ro.U_RB[t, e:e + 1]),
                                      torch.from_numpy(ro.U_DN[t, e:e + 1]),
                                      torch.from_numpy(ro.U_DB[t, e:e + 1]), m_t)
                lp_out[t, e] = float(lp)
                val_out[t, e] = float(out["value"])
    return lp_out, val_out


def main():
    torch.manual_seed(7)
    np.random.seed(7)
    E, T, SEQ = 4, 64, 32
    net = PPONet("full").eval()
    gen = ProceduralEnvGen(n_max=24, ticks=300)
    batch = gen.generate(stage=1, n_envs=E, seed=7)
    batch["active_n"] = np.array([4, 24, 4, 24], dtype=batch["active_n"].dtype)
    env = VecEdgeEnv(n_envs=E, n_max=24, ticks=300)
    env.reset_from_episode_arrays(batch)
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :24].copy(), "qb": env.sh_qb[:, :24].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    h = np.zeros((E, 32))
    ro, _ = collect_rollout(net, env, gen, 1, T, E, ema, prev, h)
    n_done = int(ro.DON.sum())
    n_chunks_with_reset = int(sum(1 for t0 in range(0, T, SEQ)
                                 for e in range(E)
                                 if ro.DON[max(0, t0 - 1):t0 + SEQ - 1, e].sum() > 0))
    lp_new, val_new = eval_chunks(net, ro, SEQ)
    valid = ro.ALIVE > 0
    max_lp = float(np.max(np.abs(lp_new - ro.OLD_LP)[valid]))
    max_val = float(np.max(np.abs(val_new - ro.VAL)[valid]))
    ratio = np.exp(lp_new[valid] - ro.OLD_LP[valid])
    approx_kl = float(np.mean(ratio - 1 - np.log(ratio)))
    clipfrac = float(np.mean(np.abs(ratio - 1) > 0.2))
    res = {"E": E, "T": T, "seq_len": SEQ, "active_n": [4, 24, 4, 24],
           "mid_rollout_dones": n_done, "chunks_containing_reset": n_chunks_with_reset,
           "max_logp_diff": max_lp, "zero_step_kl": approx_kl,
           "zero_step_clipfrac": clipfrac, "max_value_diff": max_val,
           "thresholds": {"max_logp_diff": 1e-5, "kl": 1e-9, "clipfrac": 0.0, "max_value_diff": 1e-5}}
    ok = (max_lp < 1e-5 and approx_kl < 1e-9 and clipfrac == 0.0 and max_val < 1e-5
          and n_done > 0)
    res["status"] = "PASS" if ok else "FAIL"
    out = ROOT / "v2" / "reports" / "ppo_identity_receipt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
