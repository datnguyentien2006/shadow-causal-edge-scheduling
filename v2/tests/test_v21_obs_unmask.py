"""V2.1 Pillar 1: causal B_cap unmasking in eval_val_v2.obs_from_env.

Asserts on a fake env (no simulation):
  b_cap=0 (unbounded)  => g[0:3]==0, g[10]==0, x[:,:,2]==0, x[:,:,9]==0
  b_cap=2000 (finite)  => g[10]==log1p(2000)/log1p(8000) ~= 0.8458,
                          x_local[2] == clip(sh_qb/2000, 0, 2)
  and backfill magnitude stays visible in Cond A via x[.,1] / g[4] != 0.

Run: python v2/tests/test_v21_obs_unmask.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "models"))
sys.path.insert(0, str(ROOT / "v2" / "eval"))

Ne = 4


def _fake_env():
    E = 3
    qb = np.array([[100.0, 300.0, 2500.0, 0.0],
                   [100.0, 300.0, 2500.0, 5000.0],
                   [0.0, 8000.0, 4000.0, 10.0]])
    env = SimpleNamespace(
        E=E, tick=100,
        b_cap=np.array([0.0, 2000.0, 8000.0]),
        active_n=np.full(E, Ne, dtype=np.int64),
        node_mask=np.ones((E, Ne)),
        sh_qn=np.full((E, Ne), 50.0), sh_qb=qb.copy(),
        sh_hn=np.full((E, Ne), 3.0), sh_hb=np.full((E, Ne), 7.0),
        sh_up=np.ones((E, Ne)),
        sh_seq=np.full((E, Ne), 5.0),
        last_recv=np.full((E, Ne), 90.0),
        condB=np.array([0, 1, 1]),
        _ub=SimpleNamespace(n_max=Ne, ki=np.zeros((E, 32))),
    )
    env._ub.ki[:, 24] = np.array([10.0, 20.0, 30.0])
    return env, qb


def test_obs_unmask():
    from eval_val_v2 import obs_from_env
    env, qb = _fake_env()
    E = env.E
    ema = np.zeros((E, 5))
    prev = {"qn": np.zeros((E, Ne)), "qb": np.zeros((E, Ne)),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    g, x = obs_from_env(env, ema, prev)

    # Unbounded (b_cap == 0): occupancy undefined -> all zero.
    assert np.allclose(g[0, 0:3], 0.0), g[0, 0:3]
    assert g[0, 10] == 0.0
    assert np.allclose(x[0, :, 2], 0.0), x[0, :, 2]
    assert np.allclose(x[0, :, 9], 0.0), x[0, :, 9]

    # Finite b_cap=2000: exact log ratio (no 0.10 floor) and qb/b_cap clip.
    exp_g10 = float(np.log1p(2000.0) / np.log1p(8000.0))
    assert abs(exp_g10 - 0.8458) < 5e-4, exp_g10
    assert abs(float(g[1, 10]) - exp_g10) < 1e-12, g[1, 10]
    exp_x2 = np.clip(qb[1] / 2000.0, 0.0, 2.0)
    assert np.allclose(x[1, :, 2], exp_x2, atol=1e-9), (x[1, :, 2], exp_x2)
    assert abs(float(g[2, 10]) - 1.0) < 1e-12

    # Backfill magnitude visible in BOTH conditions (Cond A can suppress).
    assert np.any(x[0, :, 1] != 0.0) and g[0, 4] != 0.0
    assert np.any(x[1, :, 1] != 0.0) and g[1, 4] != 0.0
    assert np.allclose(x[0, :, 1], np.clip(np.log1p(qb[0] / 1200.0), -10, 10), atol=1e-9)
    print(f"g10_finite={g[1,10]:.6f} (expect {exp_g10:.6f})")
    print(f"x2_finite={x[1,:,2].tolist()} expect={exp_x2.tolist()}")
    print(f"condA x1={x[0,:,1].tolist()} g4={g[0,4]:.6f} g10={g[0,10]}")


if __name__ == "__main__":
    test_obs_unmask()
    print("PASS test_v21_obs_unmask (1 test)")
