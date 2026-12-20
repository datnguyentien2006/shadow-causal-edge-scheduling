"""60-second Kaggle preflight smoke.

Run at the start of a Kaggle session (after cloning the repo) to verify
toolchain, hardware detection, Numba JIT availability, and - when the V2
environment module is present - the live VecEdgeEnv macro-step rate.
Writes preflight_report.json in the current directory.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path


def main():
    rep = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count()}
    try:
        import numba
        rep["numba"] = numba.__version__
        rep["numba_threads"] = numba.config.NUMBA_NUM_THREADS
    except Exception as e:
        rep["numba"] = f"unavailable: {e}"
    try:
        import torch
        rep["torch"] = torch.__version__
        rep["cuda_available"] = bool(torch.cuda.is_available())
        rep["gpu_name"] = torch.cuda.get_device_name(0) if rep["cuda_available"] else "cpu"
    except Exception as e:
        rep["torch"] = f"unavailable: {e}"
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "v2" / "env"))
    sys.path.insert(0, str(root / "v2" / "gen"))
    try:
        from vec_edge_env import VecEdgeEnv  # noqa: F401
        from procedural_gen import ProceduralEnvGen
        gen = ProceduralEnvGen(n_max=16, ticks=200)
        batch = gen.generate(stage=1, n_envs=2, seed=0)
        env = VecEdgeEnv(n_envs=2, n_max=16, ticks=200)
        env.reset_from_episode_arrays(batch)
        t0 = time.time()
        steps = 0
        for _ in range(20):
            env.step_mode(1)
            steps += 1
        dt = time.time() - t0
        rep["vec_edge_env"] = "ok"
        rep["macro_steps_per_s"] = round(steps / dt, 2) if dt > 0 else None
    except Exception as e:
        rep["vec_edge_env"] = f"skipped/failed: {e}"
    with open("preflight_report.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
