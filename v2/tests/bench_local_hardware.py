"""60-second local hardware shootout on the production geometry.

Benchmarks 3 configs over 3 full updates (12,288 steps, post-JIT) on
E=32, T=128, seq_len=32, num_minibatches=4 (32 chunks/mb), 2000-tick episodes:
  cpu_4t, cpu_8t, cuda_rtx4050
and picks the strictly fastest stable config.

Run: python v2/tests/bench_local_hardware.py
"""
import ctypes
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def specs():
    import torch
    n_cpu = os.cpu_count() or 1
    class M(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = M()
    m.dwLength = ctypes.sizeof(M)
    ram_gb = None
    try:
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        ram_gb = round(m.ullTotalPhys / 1e9, 1)
    except Exception:
        pass
    return {"cpu_logical": n_cpu, "ram_gb": ram_gb,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "numba_threads": os.environ.get("NUMBA_NUM_THREADS", "auto")}


CONFIGS = [
    ("cpu_4t", ["--device", "cpu", "--torch-threads", "4"]),
    ("cpu_8t", ["--device", "cpu", "--torch-threads", "8"]),
    ("cuda_rtx4050", ["--device", "cuda"]),
]


def run_cfg(name, extra):
    run_dir = ROOT / "v2" / "runs" / f"bench_{name}"
    if run_dir.exists():
        for p in run_dir.iterdir():
            if p.suffix in (".csv", ".pt", ".json"):
                p.unlink()
    cmd = [PY, str(ROOT / "v2" / "train" / "train_recurrent_ppo.py"),
           "--steps", "12288", "--E", "32", "--T", "128", "--train-episode-ticks", "2000",
           "--minibatch", "32", "--no-eval", "--run-dir", str(run_dir)] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    lines = [ln for ln in r.stdout.splitlines() if "[timing]" in ln]
    if r.returncode != 0 or not lines:
        return {"error": (r.stderr or r.stdout)[-400:]}
    last = dict(kv.split("=") for kv in re.findall(r"(\w+=[\d.eE+-]+)", lines[-1]))
    sps = float(last["steady_state_total_sps"])
    return {"steady_state_total_sps": sps,
            "env_step_s": float(last["env_step_s"]),
            "proc_gen_reset_s": float(last["proc_gen_reset_s"]),
            "rollout_infer_s": float(last["rollout_infer_s"]),
            "ppo_update_s": float(last["ppo_update_s"]),
            "projected_5M_minutes": round(5_000_000 / sps / 60.0, 1)}


def main():
    out = {"specs": specs(), "geometry": {"E": 32, "T": 128, "seq_len": 32, "num_minibatches": 4,
                                         "chunks_per_minibatch": 32, "train_episode_ticks": 2000,
                                         "bench_steps": 12288}, "configs": {}}
    for name, extra in CONFIGS:
        if name.startswith("cuda") and not _cuda():
            out["configs"][name] = {"status": "SKIP_NO_CUDA"}
            continue
        out["configs"][name] = run_cfg(name, extra)
        print(name, out["configs"][name], flush=True)
    ok = {k: v for k, v in out["configs"].items()
          if "steady_state_total_sps" in v and v.get("env_step_s") == v.get("env_step_s")}
    win = max(ok, key=lambda k: ok[k]["steady_state_total_sps"]) if ok else None
    out["winner"] = win
    out["projected_5M_minutes_winner"] = ok[win]["projected_5M_minutes"] if win else None
    p = ROOT / "v2" / "reports" / "local_hardware_shootout.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def _cuda():
    import torch
    return torch.cuda.is_available()


if __name__ == "__main__":
    main()
