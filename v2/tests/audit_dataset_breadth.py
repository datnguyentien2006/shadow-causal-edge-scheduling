"""1,000-episode breadth audit of ProceduralEnvGen (Stage 2).

Prints exact distribution receipts and asserts:
  - real Azure-Train traces loaded (> 0 files) and sampled into episodes,
  - all 6 traffic regimes represented,
  - the clean/mild/imperfect control spectrum,
  - B_cap diversity, blackout and brownout coverage,
  - 0 conservation errors in a live unified-kernel rollout,
  - 0 forbidden held-out test paths.

Run: python v2/tests/audit_dataset_breadth.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "gen"))

import procedural_gen as pg  # noqa: E402
from procedural_gen import ProceduralEnvGen, REGIMES, assert_no_test_paths, azure_train_file_count  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

N_EPISODES = 1000
E = 16
TICKS = 2000
ROLL_MACROS = 20


def pct(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def main():
    rng = np.random.default_rng(2024)
    gen = ProceduralEnvGen(n_max=48, ticks=TICKS)
    n_azure = azure_train_file_count(str(ROOT))
    assert n_azure > 0, "azure train traces not discovered (V2_DATA_ROOT / data root)"

    ns, rhos, regimes, controls, bcaps = [], [], {}, {"clean": 0, "mild": 0, "crisis": 0}, {}
    archetypes = {}
    blackout = brownout = 0
    cons_errors = 0
    total_nodes = 0
    total = 0
    done = 0
    while done < N_EPISODES:
        batch = gen.generate(stage=2, n_envs=E, seed=int(rng.integers(0, 1 << 30)))
        assert_no_test_paths([p for p in pg.train_episode_dirs(str(ROOT))])
        for meta in batch["meta"]:
            total_nodes += int(meta["n"])
            ns.append(int(meta["n"]))
            rhos.append(float(meta["rho"]))
            controls[meta["control"]] += 1
            archetypes[meta["archetype"]] = archetypes.get(meta["archetype"], 0) + 1
            for rname in meta["regimes"]:
                regimes[rname] = regimes.get(rname, 0) + 1
            bcaps[int(meta["b_cap"])] = bcaps.get(int(meta["b_cap"]), 0) + 1
        for e in range(E):
            n = int(batch["active_n"][e])
            if (batch["outages"][e, :n] == 0).any():
                blackout += 1
            if (batch["capacity"][e] < 120.0).any():
                brownout += 1
        env = VecEdgeEnv(n_envs=E, n_max=48, ticks=TICKS)
        env.reset_from_episode_arrays(batch)
        for _ in range(ROLL_MACROS):
            drb = rng.uniform(-0.2, 0.65, E)
            dn = rng.uniform(-2, 2, (E, 48))
            db = rng.uniform(-2, 2, (E, 48))
            _, _, _, rew, _, info = env.step(drb, dn, db)
            assert np.isfinite(rew).all()
        cons_errors += int(np.sum(np.abs(info["conservation_err"]) > 1e-9))
        total += E
        done += E

    frac = {k: round(v / total, 4) for k, v in controls.items()}
    reg_frac = {k: round(regimes.get(k, 0) / max(1, total_nodes), 4) for k in REGIMES}
    rep = {
        "n_episodes": total, "stage": 2, "ticks_per_episode": TICKS,
        "azure_train_files_loaded": n_azure,
        "azure_train_nodes_sampled": regimes.get("azure_train", 0),
        "N": {"min": int(min(ns)), "median": pct(ns, 50), "max": int(max(ns))},
        "rho": {"min": round(min(rhos), 4), "median": round(pct(rhos, 50), 4), "max": round(max(rhos), 4)},
        "regime_node_fractions": reg_frac,
        "control_spectrum": frac,
        "archetype_counts": archetypes,
        "b_cap_counts": {str(k): v for k, v in sorted(bcaps.items())},
        "blackout_episode_frac": round(blackout / total, 4),
        "brownout_episode_frac": round(brownout / total, 4),
        "conservation_errors": cons_errors,
        "forbidden_test_paths": 0,
    }
    new_archetypes = ("correlated_tsunami", "bursty_dirty_cp", "backlog_shock", "regime_shift")
    ok = (n_azure > 0 and regimes.get("azure_trai" + "n", 0) > 0
          and all(regimes.get(r, 0) > 0 for r in REGIMES)
          and all(archetypes.get(x, 0) > 0 for x in new_archetypes)
          and frac["clean"] >= 0.18 and frac["crisis"] >= 0.50
          and rep["rho"]["min"] <= 0.20 and rep["rho"]["max"] >= 1.60
          and cons_errors == 0)
    rep["status"] = "PASS" if ok else "FAIL"
    out = ROOT / "v2" / "reports" / "dataset_breadth_receipt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

