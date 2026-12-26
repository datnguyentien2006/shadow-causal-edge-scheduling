"""V2.1.2b Wave1 Track2 (bf-work-impl-a): reward-replay audit, read-only.

Deterministic and stochastic (no training updates, no optimizer.step) replay of
two real Val Cond-A episodes on the exact unified kernel:

  Ep1  data/traces/v35_val_N6_derated/ep000  Cond A
  Ep2  data/traces/v35_val_N6_faulty/ep001   Cond A

For every trajectory:
  * per-slice (Q1 1-33, Q2 34-66, Q3 67-99, Q4pre 100-130, Terminal 131; each
    slice step = 10 K=5 macro steps = 50 ticks = 5 s) sums of env step rewards
    r_global_t and boundary differences of the running pillar metrics
    (fresh/back/plr_off/plr_on/plr_total/undel), plus total sum check against
    -SLA_v3;
  * discounted return-to-go G_t for gamma in {trainer T.GAMMA, 1.0, 0.995,
    0.99}, averaged over t within each slice, and G_0 full-episode;
  * terminal-only counterfactual r'_131 = -SLA_v3, others 0, gamma=1,
    verified numerically for every t (all t must give -SLA_v3, uniform sign);
  * trainer-horizon view (T_rollout=128 macro steps, seq_len=32, E=4,
    n_chunks=16 in run_v212_proof_of_life.py): first T=128 macro-step chunk
    reward sum vs terminal chunk, chunk partition, and truncated discounted
    G_t inside the T=128 window with gamma_train and NO bootstrap term.

Policies:
  Ep1 deterministic: RPQ (rb_base; verify rb_base == 0), static rb=0.20,
    static rb=0.35, deterministic mu_rb=+0.111 via clip(rb_base+0.111,0,0.45).
  Ep2 deterministic: RPQ, static rb=0.10, static rb=0.20, mu_rb=+0.111.
  Stochastic step-0 (both episodes, 8 seeds each): per macro step
    z ~ N(rb_base + 0, sigma_init), executed rb = clip(z, 0, 0.45),
    sigma_init = exp(clamp(PPONet default log_std_rb)), dn = db = 0.

All actions through the exact VecEdgeEnv/UnifiedBatch kernel; observations only
from the causal evaluator (eval_val_v2.obs_from_env -> shadow_observer).  Real
trace CSVs only; procedural_gen is never imported or used.  No locked split is
touched (path guard on every episode + eval_val_v2.assert_no_test_path).

Writes ONLY: v2/reports/v212b_m2_replay.json
Run: .venv_rl\\Scripts\\python.exe v2/tests/audit_v212b_reward_replay.py
"""
import ast
import ctypes
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", str(min(4, os.cpu_count() or 1)))

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/models", "v2/eval"):
    sys.path.insert(0, str(ROOT / _p))

import eval_val_v2 as EV  # noqa: E402
from rb_base import rb_base_np  # noqa: E402
from vec_edge_env import K_MACRO, VecEdgeEnv  # noqa: E402

OUT_PATH = ROOT / "v2" / "reports" / "v212b_m2_replay.json"
TICKS = 6550
MACRO_STEPS = TICKS // K_MACRO          # 1310 macro steps (K_MACRO=5 ticks)
N_BINS = 131                            # 131 steps x 10 macros (50 ticks = 5 s)
MACROS_PER_BIN = 10
assert MACRO_STEPS == N_BINS * MACROS_PER_BIN == 1310
T_ROLLOUT = 128                         # macro steps in run_v212_proof_of_life.py
SEQ_LEN = 32
E_RUNNER = 4
N_CHUNKS = (T_ROLLOUT // SEQ_LEN) * E_RUNNER   # 16 chunks
PILLARS5 = ("pillar_fresh", "pillar_back", "pillar_plr_off", "pillar_plr_on", "pillar_undel")
PILLAR_KEYS = PILLARS5 + ("pillar_plr_total",)
SLICES = (
    ("Q1", 1, 33),
    ("Q2", 34, 66),
    ("Q3", 67, 99),
    ("Q4pre", 100, 130),
    ("Terminal", 131, 131),
)
FORBIDDEN = (
    "test_n6", "test_n32", "test_n64", "test_n100", "test_n256",
    "crossnode", "ghent", "ghent_unseen", "iot_sensor_test",
    "test", "locked_test",
)
EPISODES = {
    "Ep1": {"suite": "v35_val_N6_derated", "ep": "ep000", "cond": "A"},
    "Ep2": {"suite": "v35_val_N6_faulty", "ep": "ep001", "cond": "A"},
}
RB_MU_CONST = 0.111
STOCH_SEEDS = tuple(range(8))

_peak_mb = [0.0]


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakPagefileUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def rss_mb():
    """Return (current_rss_mb, peak_rss_mb) for this process (psapi)."""
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    ps = ctypes.windll.psapi
    ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    ps.GetProcessMemoryInfo.restype = ctypes.c_int
    p = _PMC()
    p.cb = ctypes.sizeof(p)
    if ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb):
        cur = p.WorkingSetSize / 1e6
        peak = p.PeakWorkingSetSize / 1e6
        _peak_mb[0] = max(_peak_mb[0], peak)
        return cur, peak
    return float("nan"), float("nan")


def fnum(x):
    return float(x)


def fdict(d):
    return {k: fnum(v) for k, v in d.items()}


def assert_no_forbidden(path):
    EV.assert_no_test_path(path)
    s = str(path).replace("\\", "/").lower()
    tail = s.rsplit("/traces/", 1)[-1]
    for tok in FORBIDDEN:
        if tok in tail:
            raise ValueError(f"forbidden/locked token {tok!r} in episode path {path}")
    if "/data/traces/v35_val_" not in s:
        raise ValueError(f"episode path is not a real v35_val trace: {path}")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_line(rel_path, needle):
    p = ROOT / rel_path
    if not p.exists():
        return None
    for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if needle in line:
            return {"file": rel_path, "line": i, "text": line.strip()}
    return None


def ast_module_literals(rel_path):
    p = ROOT / rel_path
    tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                _val = ast.literal_eval(node.value)
            except Exception:
                continue
            for _tgt in node.targets:
                if isinstance(_tgt, ast.Name):
                    out[_tgt.id] = _val
                elif isinstance(_tgt, (ast.Tuple, ast.List)) and isinstance(_val, (tuple, list)) and len(_tgt.elts) == len(_val):
                    for _e, _v in zip(_tgt.elts, _val):
                        if isinstance(_e, ast.Name):
                            out[_e.id] = _v
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            try:
                out[node.target.id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return out


def ast_pponet_defaults(rel_path="v2/train/train_recurrent_ppo.py"):
    p = ROOT / rel_path
    tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PPONet":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    args = item.args.args
                    defs = item.args.defaults
                    out = {}
                    for a, d in zip(args[len(args) - len(defs):], defs):
                        try:
                            out[a.arg] = ast.literal_eval(d)
                        except Exception:
                            pass
                    return out
    return {}


def probe_trainer_runtime():
    """Import the current trainer in a subprocess (keeps torch RSS out of this
    replay process) to read live T.GAMMA and PPONet default log_std_rb."""
    train_dir = str(ROOT / "v2" / "train")
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {train_dir!r})\n"
        "import train_recurrent_ppo as T\n"
        "net = T.PPONet()\n"
        "sr, sn = net.stds()\n"
        "out = {\n"
        " 'GAMMA': float(T.GAMMA), 'LAMBDA': float(T.LAMBDA),\n"
        " 'EPOCHS': int(T.EPOCHS), 'MB': int(T.MB),\n"
        " 'LOG_STD_RB_MIN': float(T.LOG_STD_RB_MIN),\n"
        " 'LOG_STD_RB_MAX': float(T.LOG_STD_RB_MAX),\n"
        " 'LOG_STD_NODE_MIN': float(T.LOG_STD_NODE_MIN),\n"
        " 'LOG_STD_NODE_MAX': float(T.LOG_STD_NODE_MAX),\n"
        " 'log_std_rb_raw': float(net.log_std_rb.detach().reshape(-1)[0]),\n"
        " 'log_std_node_raw': [float(x) for x in net.log_std_node.detach().reshape(-1)],\n"
        " 'std_rb_clamped': float(sr.reshape(-1)[0]),\n"
        " 'std_node_clamped': [float(x) for x in sn.reshape(-1)],\n"
        " 'variant': str(net.variant), 'freeze_rb_head': bool(net.freeze_rb_head),\n"
        "}\n"
        "print('PROBE_JSON=' + json.dumps(out))\n"
    )
    t0 = time.time()
    try:
        cp = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            timeout=120, cwd=str(ROOT))
        wall = time.time() - t0
        if cp.returncode == 0:
            for line in cp.stdout.splitlines():
                if line.startswith("PROBE_JSON="):
                    d = json.loads(line[len("PROBE_JSON="):])
                    d["_runtime_import_ok"] = True
                    d["_subprocess_wall_s"] = round(wall, 2)
                    d["_subprocess_returncode"] = int(cp.returncode)
                    return d
        return {"_runtime_import_ok": False, "_subprocess_wall_s": round(wall, 2),
                "_subprocess_returncode": int(cp.returncode),
                "_stderr_tail": cp.stderr[-2000:], "_stdout_tail": cp.stdout[-1000:]}
    except Exception as exc:  # noqa: BLE001
        return {"_runtime_import_ok": False, "_error": f"{type(exc).__name__}: {exc}",
                "_subprocess_wall_s": round(time.time() - t0, 2)}


def trainer_reference():
    tconst = ast_module_literals("v2/train/train_recurrent_ppo.py")
    rconst = ast_module_literals("v2/tests/run_v212_proof_of_life.py")
    pp_defaults = ast_pponet_defaults()
    runtime = probe_trainer_runtime()
    ast_gamma = float(tconst.get("GAMMA"))
    ast_log_std_rb = float(pp_defaults.get("log_std_rb"))
    ast_min = float(tconst.get("LOG_STD_RB_MIN", -1.80))
    ast_max = float(tconst.get("LOG_STD_RB_MAX", -0.55))
    ast_sigma_clamped = float(math.exp(min(max(ast_log_std_rb, ast_min), ast_max)))
    ast_sigma_raw = float(math.exp(ast_log_std_rb))
    if runtime.get("_runtime_import_ok"):
        gamma_train = float(runtime["GAMMA"])
        log_std_raw = float(runtime["log_std_rb_raw"])
        sigma_init = float(runtime["std_rb_clamped"])
        raw_diff = abs(log_std_raw - ast_log_std_rb)  # float32 tensor default vs float64 AST literal
        sigma_diff = abs(sigma_init - ast_sigma_clamped)
        runtime_matches_ast = bool(abs(gamma_train - ast_gamma) < 1e-12
                                   and raw_diff <= 1e-6 and sigma_diff <= 1e-6)
        gamma_source = "runtime import train_recurrent_ppo.T.GAMMA (subprocess)"
        sigma_source = ("runtime import train_recurrent_ppo.PPONet() default "
                        "log_std_rb -> net.stds() (subprocess)")
    else:
        gamma_train = ast_gamma
        log_std_raw = ast_log_std_rb
        sigma_init = ast_sigma_clamped
        runtime_matches_ast = False
        gamma_source = "AST literal of train_recurrent_ppo.GAMMA (runtime import failed; recorded)"
        sigma_source = "AST default of PPONet.__init__(log_std_rb) (runtime import failed; recorded)"
    assert abs(gamma_train - 1.0) < 1e-12, f"expected trainer GAMMA=1.0, got {gamma_train}"
    return {
        "gamma_train": gamma_train,
        "gamma_source": gamma_source,
        "sigma_init": sigma_init,
        "sigma_raw_exp": ast_sigma_raw,
        "sigma_source": sigma_source,
        "log_std_rb_raw": log_std_raw,
        "log_std_rb_ast_default": ast_log_std_rb,
        "log_std_rb_clamp_min": ast_min,
        "log_std_rb_clamp_max": ast_max,
        "runtime_import": runtime,
        "runtime_matches_ast": bool(runtime_matches_ast),
        "runtime_ast_log_std_rb_absdiff_float32": (abs(log_std_raw - ast_log_std_rb) if runtime.get("_runtime_import_ok") else None),
        "runtime_ast_sigma_absdiff": (abs(sigma_init - ast_sigma_clamped) if runtime.get("_runtime_import_ok") else None),
        "ast_gamma": ast_gamma,
        "trainer_ast_constants": {k: tconst.get(k) for k in (
            "GAMMA", "LAMBDA", "EPOCHS", "MB", "LR0", "REW_SCALE",
            "LOG_STD_RB_MIN", "LOG_STD_RB_MAX", "LOG_STD_NODE_MIN", "LOG_STD_NODE_MAX")},
        "pponet_init_defaults": pp_defaults,
        "runner_ast_constants": {k: rconst.get(k) for k in (
            "TICKS", "E_DEFAULT", "TT", "SEQ", "ENT_START", "ENT_END", "CHECKPOINTS")},
        "citations": {
            "trainer_gamma": find_line("v2/train/train_recurrent_ppo.py", "GAMMA = 1.0"),
            "trainer_lambda": find_line("v2/train/train_recurrent_ppo.py", "LAMBDA = 0.99"),
            "pponet_log_std_default": find_line("v2/train/train_recurrent_ppo.py", "log_std_rb=-1.2"),
            "pponet_log_std_param": find_line("v2/train/train_recurrent_ppo.py", "self.log_std_rb = nn.Parameter"),
            "pponet_stds_clamp": find_line("v2/train/train_recurrent_ppo.py", "self.log_std_rb.clamp"),
            "rollout_tobit_sample": find_line("v2/train/train_recurrent_ppo.py", "u_rb = _m_rb + std_rb"),
            "rollout_executed_clip": find_line("v2/train/train_recurrent_ppo.py", "_rb_exec = np.clip"),
            "rollout_loop_T": find_line("v2/train/train_recurrent_ppo.py", "for t in range(T):"),
            "rollout_env_step": find_line("v2/train/train_recurrent_ppo.py", "env.step(a_rb, a_dn, a_db)"),
            "macro_k": find_line("v2/env/vec_edge_env.py", "K_MACRO = 5"),
            "env_step_macro_doc": find_line("v2/env/vec_edge_env.py", "Advance one macro step (K=5 ticks)"),
            "unified_step_doc": find_line("v2/env/unified_batch.py", "advances one K=5 macro step"),
            "runner_ticks": find_line("v2/tests/run_v212_proof_of_life.py", "TICKS = 6550"),
            "runner_tt": find_line("v2/tests/run_v212_proof_of_life.py", "TT = 128"),
            "runner_seq": find_line("v2/tests/run_v212_proof_of_life.py", "SEQ = 32"),
            "runner_nchunks": find_line("v2/tests/run_v212_proof_of_life.py", "n_chunks = max(1, (TT // SEQ) * E_DEFAULT)"),
            "runner_collect": find_line("v2/tests/run_v212_proof_of_life.py", "T.collect_rollout(net, env, None, 2, TT, E_DEFAULT"),
            "full_episode_T1312": find_line("v2/tests/test_ppo_overfit_sanity.py", "TT = 1312"),
            "m2b_full_episode_T1312": find_line("v2/tests/audit_v212_m2b_rpq_overfit.py", "full-episode T=1312"),
            "eval_rule_proactive": find_line("v2/eval/eval_val_v2.py", "rb_base_np(g, x, mask) - 0.20"),
            "rb_base_formula": find_line("v2/models/rb_base.py", "active = (ratio > 0.35)"),
        },
    }


def load_episode_descriptor(name):
    spec = EPISODES[name]
    ep_path = ROOT / "data" / "traces" / spec["suite"] / spec["ep"]
    assert ep_path.is_dir(), f"missing valve episode dir {ep_path}"
    assert_no_forbidden(ep_path)
    meta_path = ep_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta.get("split") == "val_N6", f"{name}: split={meta.get('split')}"
    assert meta.get("locked") is False, f"{name}: locked={meta.get('locked')}"
    assert int(meta["ticks"]) == TICKS, f"{name}: meta ticks {meta['ticks']} != {TICKS}"
    files = {}
    for fn in ("traffic.csv", "capacity.csv", "outages.csv", "meta.json"):
        fp = ep_path / fn
        assert fp.exists(), f"missing real trace file {fp}"
        files[fn] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
    return {
        "path": str(ep_path),
        "rel_path": f"data/traces/{spec['suite']}/{spec['ep']}",
        "suite": spec["suite"], "ep": spec["ep"], "cond": spec["cond"],
        "source": "REAL trace CSVs via VecEdgeEnv.reset_from_v1_paths (backfill_twin.load_episode/load_capacity); procedural_gen not imported",
        "path_guard": "eval_val_v2.assert_no_test_path + local FORBIDDEN token guard on traces-relative path",
        "meta": {k: meta.get(k) for k in (
            "split", "locked", "num_edges", "ticks", "episode_index", "capacity_mode",
            "rotation", "scale_family", "pairing", "dc_pool", "episode_sim_seconds",
            "warmup_s", "measure_s", "tail_s", "dt_s")},
        "files": files,
    }, ep_path


def returns_for_bins(r_bins, gamma):
    n = len(r_bins)
    G = [0.0] * n
    acc = 0.0
    for t in range(n - 1, -1, -1):
        acc = r_bins[t] + gamma * acc
        G[t] = acc
    # G_0 = full-episode return from before the first reward = G_1 (index 0)
    return float(G[0]), G


def slice_of_bins(lo, hi):
    return slice(lo - 1, hi)


def run_trajectory(ep_path, episode_name, cond, policy, gamma_set, sigma_init=None):
    """Replay one full 1310-macro episode (E=1) with the given policy."""
    assert_no_forbidden(ep_path)
    t_start = time.time()
    env = VecEdgeEnv(n_envs=1, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths([(ep_path, EV._cond_kw(cond))])
    Ne = env._ub.n_max
    m0 = env._ub.metrics(0)
    initial_sla = float(m0["slaV3"])
    initial_pillars = {pk: float(m0[pk]) for pk in PILLARS5}

    ema = np.zeros((1, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(1), "tokens": np.zeros(1)}

    noise = None
    if policy["kind"] == "stochastic":
        rng = np.random.default_rng(int(policy["seed"]))
        noise = rng.standard_normal(MACRO_STEPS)

    r_macro = []
    sla_macro = []
    pillars_macro = {pk: [] for pk in PILLARS5}
    rb_base_hist = []
    rb_exec_hist = []
    z_lat_hist = []
    max_tel_err = 0.0
    prev_sla = 0.0  # VecEdgeEnv._prev_sla after reset (_reset_compat_arrays zeros)
    max_cons = 0.0
    zeros_dn = np.zeros((1, Ne))

    for k in range(MACRO_STEPS + 5):
        if bool(env.done_flag.all()):
            break
        g, x = EV.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float64)
        rb_base = np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1)
        kind = policy["kind"]
        if kind == "rpq":
            rb_exec = np.clip(rb_base, 0.0, 0.45)
            z_lat = rb_exec.copy()
        elif kind == "static":
            rb_exec = np.full(1, float(policy["rb"]), dtype=np.float64)
            z_lat = rb_exec.copy()
        elif kind == "mu":
            rb_exec = np.clip(rb_base + float(policy["mu_rb"]), 0.0, 0.45)
            z_lat = rb_exec.copy()
        elif kind == "stochastic":
            if k >= len(noise):
                raise RuntimeError(f"trajectory longer than pre-drawn noise: k={k}")
            z_lat = rb_base + sigma_init * float(noise[k])
            rb_exec = np.clip(z_lat, 0.0, 0.45)
        else:
            raise ValueError(f"unknown policy kind {kind}")
        delta = rb_exec - 0.20
        _, _, _, rew, done, info = env.step(delta, zeros_dn, zeros_dn)
        r = float(rew[0])
        sla_t = float(info["sla_v3"][0])
        r_macro.append(r)
        sla_macro.append(sla_t)
        for pk in PILLARS5:
            pillars_macro[pk].append(float(info[pk][0]))
        rb_base_hist.append(float(rb_base[0]))
        rb_exec_hist.append(float(rb_exec[0]))
        z_lat_hist.append(float(z_lat[0]))
        max_tel_err = max(max_tel_err, abs(r + (sla_t - prev_sla)))
        prev_sla = sla_t
        max_cons = max(max_cons, abs(float(info["conservation_err"][0])))
        if bool(env.done_flag.all()):
            break

    n_macro = len(r_macro)
    tick_final = int(env.tick)
    done_final = bool(env.done_flag.all())
    mf = env._ub.metrics(0)
    final_sla = float(mf["slaV3"])
    final_pillars = {pk: float(mf[pk]) for pk in PILLARS5}
    final_pillars["pillar_plr_total"] = final_pillars["pillar_plr_off"] + final_pillars["pillar_plr_on"]
    final_cons = float(mf["conservation_err"])
    del env, ema, prev, g, x, mask, rb_base, rb_exec, z_lat, zeros_dn
    gc.collect()

    if n_macro != MACRO_STEPS:
        raise RuntimeError(f"{episode_name} {policy['name']}: expected {MACRO_STEPS} macros, got {n_macro}")
    if tick_final != TICKS:
        raise RuntimeError(f"{episode_name} {policy['name']}: tick_final={tick_final} != {TICKS}")

    # ---- bins (131 slices of 10 macro steps) ----
    r_bins = [float(np.sum(r_macro[i * MACROS_PER_BIN:(i + 1) * MACROS_PER_BIN])) for i in range(N_BINS)]
    delta_bins = {pk: [] for pk in PILLARS5}
    prev_b = dict(initial_pillars)
    for i in range(N_BINS):
        end_idx = (i + 1) * MACROS_PER_BIN - 1
        cur = {pk: pillars_macro[pk][end_idx] for pk in PILLARS5}
        for pk in PILLARS5:
            delta_bins[pk].append(cur[pk] - prev_b[pk])
        prev_b = cur
    delta_bins["pillar_plr_total"] = [delta_bins["pillar_plr_off"][i] + delta_bins["pillar_plr_on"][i]
                                      for i in range(N_BINS)]

    # slice aggregates
    r_slice = {}
    pillar_delta_slice = {}
    for sname, lo, hi in SLICES:
        sl = slice_of_bins(lo, hi)
        r_slice[sname] = float(np.sum(r_bins[sl]))
        pillar_delta_slice[sname] = {pk: float(np.sum(delta_bins[pk][sl])) for pk in PILLAR_KEYS}
    # invariance check: slice sums equal bin sums
    r_slice_sum_diff = abs(sum(r_slice.values()) - sum(r_bins))

    delta_total = {pk: float(np.sum(delta_bins[pk])) for pk in PILLAR_KEYS}
    pillar_delta_total_sum = {pk: float(delta_total[pk] + initial_pillars.get(pk, 0.0))
                              for pk in PILLAR_KEYS}
    # pillar_plr_total initial = off+on
    init_plr_total = initial_pillars["pillar_plr_off"] + initial_pillars["pillar_plr_on"]
    pillar_delta_plus_initial_minus_final = {
        pk: float(delta_total[pk] + (init_plr_total if pk == "pillar_plr_total"
                                     else initial_pillars[pk]) - final_pillars[pk])
        for pk in PILLAR_KEYS
    }

    sum_r = float(np.sum(r_macro))
    neg_sla_final = -final_sla
    sum_check_diff = sum_r - neg_sla_final
    sla_minus_pillars = final_sla - sum(final_pillars[pk] for pk in PILLARS5)

    # ---- returns ----
    returns_block = {}
    g0_by_label = {}
    g_slice_mean_by_label = {}
    for label, gamma in gamma_set:
        g0, G = returns_for_bins(r_bins, gamma)
        g0_by_label[label] = g0
        g_slice_mean = {}
        for sname, lo, hi in SLICES:
            sl = slice_of_bins(lo, hi)
            g_slice_mean[sname] = float(np.mean(G[sl]))
        g_slice_mean_by_label[label] = g_slice_mean
        returns_block[label] = {
            "gamma": gamma,
            "G0_full_episode": g0,
            "G0_equals_G1_index0": abs(g0 - G[0]) == 0.0,
            "G_t_step": G,
            "G_t_slice_mean": g_slice_mean,
            "G_t_min": float(np.min(G)), "G_t_max": float(np.max(G)),
        }

    # ---- terminal-only counterfactual ----
    r_prime = [0.0] * N_BINS
    r_prime[N_BINS - 1] = -final_sla
    gp0, Gp = returns_for_bins(r_prime, 1.0)
    devs = [abs(v - (-final_sla)) for v in Gp] + [abs(gp0 - (-final_sla))]
    max_dev = float(max(devs))
    signs = set(0 if abs(v) < 1e-15 else (1 if v > 0 else -1) for v in Gp)
    sign_uniform = len(signs) == 1
    sign_val = next(iter(signs)) if sign_uniform else 0
    terminal_cf = {
        "definition": "r'_131 = -SLA_v3, r'_t=0 for t!=131, gamma=1.0",
        "expected_value": -final_sla,
        "G0_prime": gp0,
        "G_prime_t_min": float(np.min(Gp)), "G_prime_t_max": float(np.max(Gp)),
        "max_abs_G_prime_minus_neg_sla": max_dev,
        "all_t_equal_expected": bool(max_dev <= 1e-12 * max(1.0, abs(final_sla))),
        "exact_equal": bool(max_dev == 0.0),
        "sign_uniform_all_t": bool(sign_uniform),
        "sign": int(sign_val),
    }

    # ---- trainer horizon view (macro-level T_rollout=128) ----
    r_macro_np = np.asarray(r_macro, dtype=np.float64)
    gamma_train = next(g for lab, g in gamma_set if lab == "gamma_train")
    # truncated window steps 1..128 macros, no bootstrap term
    w = np.zeros(T_ROLLOUT)
    acc = 0.0
    for k in range(T_ROLLOUT - 1, -1, -1):
        acc = float(r_macro_np[k]) + gamma_train * acc
        w[k] = acc
    # chunk partition of macros in T=128 chunks (10 full + final 30)
    chunks = []
    start = 1
    total_r = float(np.sum(r_macro_np))
    while start <= MACRO_STEPS:
        end = min(MACRO_STEPS, start + T_ROLLOUT - 1)
        rsum = float(np.sum(r_macro_np[start - 1:end]))
        sla_prev = 0.0 if start == 1 else float(sla_macro[start - 2])
        sla_end = float(sla_macro[end - 1])
        chunks.append({
            "chunk_index": len(chunks) + 1,
            "start_macro": start, "end_macro": end, "n_macros": end - start + 1,
            "r_sum": rsum, "sla_change": sla_end - sla_prev,
            "share_of_total_r": (rsum / total_r) if total_r != 0.0 else None,
        })
        start = end + 1
    first_T128 = float(np.sum(r_macro_np[:T_ROLLOUT]))
    last_T128 = float(np.sum(r_macro_np[-T_ROLLOUT:]))
    terminal_partial = float(chunks[-1]["r_sum"])
    # bin-view splits (131 bins = 128 + 3)
    first_128_bins = float(np.sum(r_bins[:128]))
    last_3_bins = float(np.sum(r_bins[128:]))
    terminal_bin = float(r_bins[130])
    trainer_horizon = {
        "first_T128_macro_sum": first_T128,
        "first_T128_share_of_total_r": first_T128 / total_r if total_r != 0.0 else None,
        "first_T128_sla_change": float(sla_macro[T_ROLLOUT - 1]) - initial_sla,
        "terminal_T128_macro_sum": last_T128,
        "terminal_T128_share_of_total_r": last_T128 / total_r if total_r != 0.0 else None,
        "terminal_partial_chunk_sum": terminal_partial,
        "terminal_partial_chunk_n_macros": int(chunks[-1]["n_macros"]),
        "chunks_T128_macro": chunks,
        "bins_first128_sum": first_128_bins,
        "bins_last3_sum": last_3_bins,
        "terminal_bin131_sum": terminal_bin,
        "window_T128": {
            "steps": "macro steps 1..128 (5 ticks each = 640 ticks)",
            "gamma": gamma_train,
            "bootstrap_term_absent": True,
            "first_chunk_reward_sum": float(w[0]),
            "G_t_window_step": [float(v) for v in w],
            "G_t_window_mean": float(np.mean(w)),
            "G_t_window_last_step": float(w[-1]),
            "G0_full_episode_same_gamma": g0_by_label["gamma_train"],
            "continuation_omitted_at_step128": float(g0_by_label["gamma_train"]) - float(w[0]),
        },
        "terminal_T128_window_summary": {
            "steps": "macro steps 1183..1310 (last 128 macros)",
            "gamma": gamma_train,
            "bootstrap_term_absent": True,
            "reward_sum": last_T128,
        },
    }

    dur = time.time() - t_start
    rb_base_max = max(abs(v) for v in rb_base_hist) if rb_base_hist else 0.0
    rb_base_nz = sum(1 for v in rb_base_hist if v != 0.0)
    rb_exec_mean = float(np.mean(rb_exec_hist))
    rb_exec_std = float(np.std(rb_exec_hist))
    rb_exec_min = float(np.min(rb_exec_hist))
    rb_exec_max = float(np.max(rb_exec_hist))
    p_rb0 = float(np.mean([v == 0.0 for v in rb_exec_hist]))
    rb_base_stats = {"max_abs": rb_base_max, "n_nonzero": int(rb_base_nz),
                     "all_zero": bool(rb_base_nz == 0), "mean": float(np.mean(rb_base_hist))}
    rb_exec_stats = {"mean": rb_exec_mean, "std": rb_exec_std, "min": rb_exec_min,
                     "max": rb_exec_max, "p_rb_eq0": p_rb0,
                     "n_steps": len(rb_exec_hist)}
    z_stats = {"mean": float(np.mean(z_lat_hist)), "std": float(np.std(z_lat_hist)),
               "min": float(np.min(z_lat_hist)), "max": float(np.max(z_lat_hist))}

    traj = {
        "episode": episode_name, "policy": policy["name"], "kind": policy["kind"],
        "policy_spec": {k: (v if k != "seed" else int(v)) for k, v in policy.items() if k != "name"},
        "n_macro_steps": n_macro, "ticks_final": tick_final, "done": done_final,
        "initial_sla_v3": initial_sla,
        "initial_pillars": fdict(initial_pillars),
        "rb_base_stats": rb_base_stats,
        "rb_exec_stats": rb_exec_stats,
        "latent_z_stats": z_stats,
        "sla_final": final_sla,
        "pillars_final": fdict(final_pillars),
        "conservation_err_final": final_cons,
        "conservation_err_max_abs": max_cons,
        "r_global_step": r_bins,
        "r_global_slice": r_slice,
        "pillar_delta_step": {pk: delta_bins[pk] for pk in PILLAR_KEYS},
        "pillar_delta_slice": pillar_delta_slice,
        "pillar_delta_total": delta_total,
        "checks": {
            "sum_r_global": sum_r,
            "neg_sla_final": neg_sla_final,
            "sum_r_minus_neg_sla": sum_check_diff,
            "sum_r_minus_neg_sla_abs": abs(sum_check_diff),
            "sum_check_exact_zero": bool(sum_check_diff == 0.0),
            "sum_check_pass_1e-9": bool(abs(sum_check_diff) <= 1e-9),
            "max_abs_reward_telescoping_err": max_tel_err,
            "max_abs_reward_telescoping_err_pass_1e-12": bool(max_tel_err <= 1e-12),
            "sum_r_slices_minus_bins_abs": r_slice_sum_diff,
            "pillar_delta_plus_initial_minus_final": pillar_delta_plus_initial_minus_final,
            "pillar_delta_total_plus_initial": pillar_delta_total_sum,
            "sla_minus_sum_5pillars": sla_minus_pillars,
            "sla_minus_sum_5pillars_abs": abs(sla_minus_pillars),
        },
        "returns": {
            "discount_applied_per": "131-step bin t (bin = 10 K=5 macro steps = 50 ticks = 5 s)",
            "G_0_note": "G_0 computed as full-episode discounted return from before t=1; equals G_1 (index t=1)",
            "gammas": returns_block,
        },
        "terminal_only_counterfactual": terminal_cf,
        "trainer_horizon": trainer_horizon,
        "wall_s": round(dur, 3),
    }
    return traj


def build_gamma_set(gamma_train):
    labels = [("gamma_train", float(gamma_train)), ("gamma_1.0", 1.0),
              ("gamma_0.995", 0.995), ("gamma_0.990", 0.99)]
    out = []
    for label, gamma in labels:
        out.append((label, float(gamma)))
    return out


def aggregate_stochastic(per_seed, policy_names_note):
    """Mean/std/min/max across stochastic seeds for SLA, pillars, slices, returns."""
    trajs = [per_seed[str(s)] for s in STOCH_SEEDS if str(s) in per_seed]
    keys_p = PILLAR_KEYS

    def stat(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std()),
                "min": float(arr.min()), "max": float(arr.max()), "n": int(arr.size)}

    agg = {
        "n_seeds": len(trajs),
        "seeds": [int(s) for s in STOCH_SEEDS],
        "note": policy_names_note,
        "sla_final": stat([t["sla_final"] for t in trajs]),
        "pillars_final": {pk: stat([t["pillars_final"][pk] for t in trajs]) for pk in keys_p},
        "rb_exec_mean": stat([t["rb_exec_stats"]["mean"] for t in trajs]),
        "rb_exec_p_rb_eq0": stat([t["rb_exec_stats"]["p_rb_eq0"] for t in trajs]),
        "rb_base_all_zero_every_seed": all(t["rb_base_stats"]["all_zero"] for t in trajs),
        "sum_check_all_pass_1e-9": all(t["checks"]["sum_check_pass_1e-9"] for t in trajs),
        "sum_check_abs_max": float(max(t["checks"]["sum_r_minus_neg_sla_abs"] for t in trajs)),
        "r_global_slice_mean": {},
        "r_global_slice_std": {},
        "G_t_slice_mean_of_seed_means": {},
        "G0_mean": {},
        "terminal_cf_all_equal_every_seed": all(
            t["terminal_only_counterfactual"]["all_t_equal_expected"] and
            t["terminal_only_counterfactual"]["sign_uniform_all_t"] for t in trajs),
    }
    for sname, _lo, _hi in SLICES:
        rs = [t["r_global_slice"][sname] for t in trajs]
        agg["r_global_slice_mean"][sname] = float(np.mean(rs))
        agg["r_global_slice_std"][sname] = float(np.std(rs))
    for label in ("gamma_train", "gamma_1.0", "gamma_0.995", "gamma_0.990"):
        agg["G_t_slice_mean_of_seed_means"][label] = {
            sname: float(np.mean([t["returns"]["gammas"][label]["G_t_slice_mean"][sname]
                                  for t in trajs]))
            for sname, _lo, _hi in SLICES}
        agg["G0_mean"][label] = float(np.mean([t["returns"]["gammas"][label]["G0_full_episode"]
                                               for t in trajs]))
    # pillar delta slice mean
    agg["pillar_delta_slice_mean"] = {
        sname: {pk: float(np.mean([t["pillar_delta_slice"][sname][pk] for t in trajs]))
                for pk in keys_p}
        for sname, _lo, _hi in SLICES}
    return agg


def compare_pair(hi_traj, lo_traj, gamma_labels, hi_name, lo_name):
    out = {"hi": hi_name, "lo": lo_name,
           "diff_definition": "diff = hi - lo; G_t is discounted sum of r_global where r=-delta(SLA_v3)"}
    for label, gamma in gamma_labels:
        per_slice = {}
        diffs = []
        for sname, _lo, _hi in SLICES:
            gh = hi_traj["returns"]["gammas"][label]["G_t_slice_mean"][sname]
            gl = lo_traj["returns"]["gammas"][label]["G_t_slice_mean"][sname]
            rh = hi_traj["r_global_slice"][sname]
            rl = lo_traj["r_global_slice"][sname]
            d = gh - gl
            diffs.append(d)
            per_slice[sname] = {
                "G_t_mean_hi": gh, "G_t_mean_lo": gl, "diff_G_t_hi_minus_lo": d,
                "r_sum_hi": rh, "r_sum_lo": rl, "diff_r_sum_hi_minus_lo": rh - rl,
                "sign": 0 if d == 0.0 else (1 if d > 0 else -1),
            }
        sign_seq = [per_slice[s[0]]["sign"] for s in SLICES]
        flips = []
        for i in range(1, len(SLICES)):
            if sign_seq[i] != sign_seq[i - 1]:
                flips.append(f"{SLICES[i - 1][0]}->{SLICES[i][0]} ({sign_seq[i-1]} to {sign_seq[i]})")
        out[label] = {
            "gamma": gamma,
            "per_slice": per_slice,
            "G0_full_episode_hi": hi_traj["returns"]["gammas"][label]["G0_full_episode"],
            "G0_full_episode_lo": lo_traj["returns"]["gammas"][label]["G0_full_episode"],
            "G0_diff_hi_minus_lo": (hi_traj["returns"]["gammas"][label]["G0_full_episode"]
                                    - lo_traj["returns"]["gammas"][label]["G0_full_episode"]),
            "all_slices_diff_negative": bool(all(d < 0 for d in diffs)),
            "all_slices_diff_positive": bool(all(d > 0 for d in diffs)),
            "all_slices_diff_zero": bool(all(d == 0 for d in diffs)),
            "n_slices_negative": int(sum(1 for d in diffs if d < 0)),
            "n_slices_positive": int(sum(1 for d in diffs if d > 0)),
            "n_slices_zero": int(sum(1 for d in diffs if d == 0)),
            "flips_between_slices": flips,
            "has_flip": bool(len(flips) > 0),
        }
    out["convention_note"] = (
        "r_global_t = sum of env step rewards = -delta(SLA_v3) over the 10 macros in "
        "step t, so G_t is negative cumulative remaining SLA damage: HIGHER G_t "
        "(less negative) is BETTER under standard return maximization. A negative "
        "diff (hi-lo) therefore means the higher-rb run has LOWER G_t and is WORSE "
        "on this return metric, not better. Sign flips are reported numerically."
    )
    return out


def main():
    t_all0 = time.time()
    cur, peak = rss_mb()
    print(f"[v212b] start rss={cur:.1f}MB peak={peak:.1f}MB", flush=True)

    trainer = trainer_reference()
    gamma_train = trainer["gamma_train"]
    sigma_init = trainer["sigma_init"]
    gamma_set = build_gamma_set(gamma_train)
    gamma_labels = [(lab, g) for lab, g in gamma_set]
    print(f"[v212b] trainer GAMMA={gamma_train} sigma_init={sigma_init:.9f} "
          f"(runtime_ok={trainer['runtime_import'].get('_runtime_import_ok')})", flush=True)

    episodes_desc = {}
    ep_paths = {}
    for ename in ("Ep1", "Ep2"):
        desc, path = load_episode_descriptor(ename)
        episodes_desc[ename] = desc
        ep_paths[ename] = path
        print(f"[v212b] {ename}: {desc['rel_path']} meta_split={desc['meta']['split']} "
              f"locked={desc['meta']['locked']} num_edges={desc['meta']['num_edges']}", flush=True)

    det_policies = {
        "Ep1": [
            {"name": "rpq_rb0", "kind": "rpq"},
            {"name": "static_rb0.20", "kind": "static", "rb": 0.20},
            {"name": "static_rb0.35", "kind": "static", "rb": 0.35},
            {"name": "mu0.111", "kind": "mu", "mu_rb": RB_MU_CONST},
        ],
        "Ep2": [
            {"name": "rpq_rb0", "kind": "rpq"},
            {"name": "static_rb0.10", "kind": "static", "rb": 0.10},
            {"name": "static_rb0.20", "kind": "static", "rb": 0.20},
            {"name": "mu0.111", "kind": "mu", "mu_rb": RB_MU_CONST},
        ],
    }

    trajectories = {}
    for ename in ("Ep1", "Ep2"):
        trajectories[ename] = {}
        ep_path = ep_paths[ename]
        cond = EPISODES[ename]["cond"]
        for pol in det_policies[ename]:
            traj = run_trajectory(ep_path, ename, cond, pol, gamma_set, sigma_init=sigma_init)
            trajectories[ename][pol["name"]] = traj
            print(f"[v212b] {ename} {pol['name']}: SLA={traj['sla_final']:.6f} "
                  f"sumdiff={traj['checks']['sum_r_minus_neg_sla']:.3e} "
                  f"rbsum={traj['rb_exec_stats']['mean']:.4f} "
                  f"rb_base_all0={traj['rb_base_stats']['all_zero']} "
                  f"wall={traj['wall_s']:.2f}s rss={rss_mb()[0]:.0f}MB", flush=True)
        # stochastic step-0, 8 seeds per episode policy
        per_seed = {}
        for seed in STOCH_SEEDS:
            pol = {"name": f"stochastic_step0_seed{seed}", "kind": "stochastic",
                   "seed": int(seed), "sigma_init": float(sigma_init), "mu_rb_mean": 0.0,
                   "dn_db": "0 (deterministic zeros; rb-only stochastic per dispatch)"}
            traj = run_trajectory(ep_path, ename, cond, pol, gamma_set, sigma_init=sigma_init)
            per_seed[str(seed)] = traj
            print(f"[v212b] {ename} stoch seed{seed}: SLA={traj['sla_final']:.4f} "
                  f"rb_mean={traj['rb_exec_stats']['mean']:.4f} "
                  f"p0={traj['rb_exec_stats']['p_rb_eq0']:.3f} "
                  f"sumdiff={traj['checks']['sum_r_minus_neg_sla']:.2e}", flush=True)
        traj_stoch = {
            "policy": "stochastic_step0",
            "description": "z ~ N(rb_base + 0, sigma_init) per macro step; executed rb=clip(z,0,0.45); delta_rb=rb-0.20; dn=db=0; 8 seeds",
            "sigma_init": float(sigma_init),
            "sigma_init_source": trainer["sigma_source"],
            "log_std_rb_raw": float(trainer["log_std_rb_raw"]),
            "seeds": list(STOCH_SEEDS),
            "rng": "numpy.random.default_rng(seed); pre-draw standard_normal(1310) once per seed; step k uses noise[k]",
            "dn_db": "0 (rb-only stochastic step-0 per dispatch formula)",
            "per_seed": per_seed,
            "aggregate": aggregate_stochastic(
                per_seed, "mean/std/min/max over 8 seeds; each seed is one full 1310-macro episode replay"),
        }
        trajectories[ename]["stochastic_step0"] = traj_stoch
        agg = traj_stoch["aggregate"]
        print(f"[v212b] {ename} stochastic aggregate: SLA mean={agg['sla_final']['mean']:.6f} "
              f"std={agg['sla_final']['std']:.6f} "
              f"pillars={ {k: round(agg['pillars_final'][k]['mean'], 4) for k in PILLARS5} }", flush=True)

    # cross-check RPQ against existing Wave2 proof-of-life receipt (read-only)
    xcheck = {}
    receipt = ROOT / "v2" / "reports" / "v212_pol_trackA.json"
    if receipt.exists():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        runs = {r.get("id"): r for r in doc.get("runs", [])}
        for ename in ("Ep1", "Ep2"):
            rep = runs.get(ename)
            if rep is not None:
                ref = float(rep["rpq_step0"]["slaV3"])
                ours = float(trajectories[ename]["rpq_rb0"]["sla_final"])
                xcheck[ename] = {
                    "receipt": str(receipt.relative_to(ROOT)).replace("\\", "/"),
                    "receipt_rpq_sla": ref, "replay_rpq_sla": ours,
                    "diff": ours - ref, "abs_diff": abs(ours - ref),
                }
    else:
        xcheck["note"] = "v2/reports/v212_pol_trackA.json absent; no receipt cross-check"

    # comparisons
    def get_traj(ename, pname):
        return trajectories[ename][pname]

    sign_comparisons = {
        "Ep1": {
            "primary_rb0.35_minus_rb0": compare_pair(
                get_traj("Ep1", "static_rb0.35"), get_traj("Ep1", "rpq_rb0"),
                gamma_labels, "static_rb0.35", "rpq_rb0"),
            "extra_rb0.20_minus_rb0": compare_pair(
                get_traj("Ep1", "static_rb0.20"), get_traj("Ep1", "rpq_rb0"),
                gamma_labels, "static_rb0.20", "rpq_rb0"),
            "extra_mu0.111_minus_rb0": compare_pair(
                get_traj("Ep1", "mu0.111"), get_traj("Ep1", "rpq_rb0"),
                gamma_labels, "mu0.111", "rpq_rb0"),
            "rb0_is_rpq_rb_base_identically_zero": bool(
                get_traj("Ep1", "rpq_rb0")["rb_base_stats"]["all_zero"]),
        },
        "Ep2": {
            "primary_rb0.20_minus_rb0": compare_pair(
                get_traj("Ep2", "static_rb0.20"), get_traj("Ep2", "rpq_rb0"),
                gamma_labels, "static_rb0.20", "rpq_rb0"),
            "extra_rb0.10_minus_rb0": compare_pair(
                get_traj("Ep2", "static_rb0.10"), get_traj("Ep2", "rpq_rb0"),
                gamma_labels, "static_rb0.10", "rpq_rb0"),
            "extra_rb0.20_minus_rb0.10": compare_pair(
                get_traj("Ep2", "static_rb0.20"), get_traj("Ep2", "static_rb0.10"),
                gamma_labels, "static_rb0.20", "static_rb0.10"),
            "extra_mu0.111_minus_rb0": compare_pair(
                get_traj("Ep2", "mu0.111"), get_traj("Ep2", "rpq_rb0"),
                gamma_labels, "mu0.111", "rpq_rb0"),
            "rb0_is_rpq_rb_base_identically_zero": bool(
                get_traj("Ep2", "rpq_rb0")["rb_base_stats"]["all_zero"]),
        },
    }

    # terminal counterfactual summary
    cf_summary = {}
    all_trajs = []
    for ename in ("Ep1", "Ep2"):
        for pname, tr in trajectories[ename].items():
            if pname == "stochastic_step0":
                for s in STOCH_SEEDS:
                    all_trajs.append((ename, f"stochastic_step0_seed{s}", tr["per_seed"][str(s)]))
            else:
                all_trajs.append((ename, pname, tr))
    for ename, pname, tr in all_trajs:
        cf = tr["terminal_only_counterfactual"]
        cf_summary[f"{ename}|{pname}"] = {
            "sla_final": tr["sla_final"], "expected_value": cf["expected_value"],
            "max_abs_G_prime_minus_neg_sla": cf["max_abs_G_prime_minus_neg_sla"],
            "all_t_equal_expected": cf["all_t_equal_expected"],
            "sign_uniform_all_t": cf["sign_uniform_all_t"], "sign": cf["sign"],
        }
    cf_agg = {
        "n_trajectories": len(cf_summary),
        "all_t_equal_expected_every_trajectory": all(v["all_t_equal_expected"] for v in cf_summary.values()),
        "sign_uniform_every_trajectory": all(v["sign_uniform_all_t"] for v in cf_summary.values()),
        "max_abs_deviation_all_trajectories": float(max(v["max_abs_G_prime_minus_neg_sla"] for v in cf_summary.values())),
        "sign_counts": {str(s): int(sum(1 for v in cf_summary.values() if v["sign"] == s))
                        for s in sorted(set(v["sign"] for v in cf_summary.values()))},
        "per_trajectory": cf_summary,
        "note": "r'_131 = -SLA_v3, others 0, gamma=1: G'_t = -SLA_v3 for every t=1..131 (G'_0 same).",
    }

    # trainer horizon top-level view
    cfg_doc = None
    if receipt.exists():
        try:
            cfg_doc = json.loads(receipt.read_text(encoding="utf-8")).get("config")
        except Exception as exc:  # noqa: BLE001
            cfg_doc = {"read_error": f"{type(exc).__name__}: {exc}"}
    trainer_horizon_view = {
        "runner_config_receipt": cfg_doc,
        "runner_constants_ast": trainer["runner_ast_constants"],
        "geometry": {
            "ticks_per_episode": TICKS,
            "k_macro": K_MACRO,
            "macro_steps_per_episode": MACRO_STEPS,
            "bin_definition": "requested slice step t = 10 macro steps = 50 ticks = 5.0 s",
            "n_requested_bins": N_BINS,
            "t_rollout_macro_steps": T_ROLLOUT,
            "seq_len_macro_steps": SEQ_LEN,
            "e_copies": E_RUNNER,
            "n_chunks_derived": N_CHUNKS,
            "steps_per_update_derived": 16,
            "t_rollout_ticks_covered": T_ROLLOUT * K_MACRO,
            "t_rollout_fraction_of_episode": T_ROLLOUT / MACRO_STEPS,
            "t_rollout_bins_covered": T_ROLLOUT / MACROS_PER_BIN,
            "full_episode_rollout_T_used_elsewhere": 1312,
            "full_episode_T1312_citation": trainer["citations"]["full_episode_T1312"],
            "answer_to_128_plus_3_question": (
                "EXACT FROM CODE/CONFIG: run_v212_proof_of_life.py uses T_rollout TT=128 "
                "(collect_rollout loop t in range(T) calls env.step once per macro step; "
                "each macro = K_MACRO=5 ticks). So T=128 covers macro steps 1..128 = 640 "
                "ticks = 9.77% of the 6550-tick / 1310-macro episode, i.e. 12.8 of the "
                "131 requested 50-tick bins - it does NOT cover 131 step units and is not "
                "a 128+3 split of 131. The 131 requested bins split 128+3 only at bin "
                "level (bins 1..128 = first 1280 macros; bins 129..131 = last 30 macros). "
                "Full-episode coverage requires T=1312 macro steps (test_ppo_overfit_sanity "
                "TT=1312), not T=128."
            ),
            "n_chunks_note": (
                "n_chunks=16 in run_v212_proof_of_life = (TT//SEQ)*E = (128//32)*4 = 4 "
                "seq-chunks of 32 macros per env copy x 4 identical env copies; NOT 16 "
                "temporal chunks. Each env reset executes T=128 macros per collect_rollout."
            ),
        },
        "per_trajectory_summary": {},
    }
    for ename in ("Ep1", "Ep2"):
        for pname, tr in trajectories[ename].items():
            if pname == "stochastic_step0":
                continue
            th = tr["trainer_horizon"]
            trainer_horizon_view["per_trajectory_summary"][f"{ename}|{pname}"] = {
                "first_T128_macro_sum": th["first_T128_macro_sum"],
                "first_T128_share_of_total_r": th["first_T128_share_of_total_r"],
                "terminal_T128_macro_sum": th["terminal_T128_macro_sum"],
                "terminal_T128_share_of_total_r": th["terminal_T128_share_of_total_r"],
                "terminal_partial_chunk_30_sum": th["terminal_partial_chunk_sum"],
                "bins_first128_sum": th["bins_first128_sum"],
                "bins_last3_sum": th["bins_last3_sum"],
                "terminal_bin131_sum": th["terminal_bin131_sum"],
                "window_T128_G1": th["window_T128"]["first_chunk_reward_sum"],
                "window_T128_mean_G_t": th["window_T128"]["G_t_window_mean"],
                "continuation_omitted_at_step128": th["window_T128"]["continuation_omitted_at_step128"],
            }
        st = trajectories[ename]["stochastic_step0"]
        trainer_horizon_view["per_trajectory_summary"][f"{ename}|stochastic_step0_seed_mean"] = {
            "first_T128_macro_sum_mean": float(np.mean(
                [st["per_seed"][str(s)]["trainer_horizon"]["first_T128_macro_sum"] for s in STOCH_SEEDS])),
            "terminal_T128_macro_sum_mean": float(np.mean(
                [st["per_seed"][str(s)]["trainer_horizon"]["terminal_T128_macro_sum"] for s in STOCH_SEEDS])),
            "bins_first128_sum_mean": float(np.mean(
                [st["per_seed"][str(s)]["trainer_horizon"]["bins_first128_sum"] for s in STOCH_SEEDS])),
            "bins_last3_sum_mean": float(np.mean(
                [st["per_seed"][str(s)]["trainer_horizon"]["bins_last3_sum"] for s in STOCH_SEEDS])),
            "terminal_bin131_sum_mean": float(np.mean(
                [st["per_seed"][str(s)]["trainer_horizon"]["terminal_bin131_sum"] for s in STOCH_SEEDS])),
        }

    # summary table
    summary = {"episodes": {}, "sign_comparison_headline": {}, "checks": {}}
    for ename in ("Ep1", "Ep2"):
        ep_sum = {}
        for pname, tr in trajectories[ename].items():
            if pname == "stochastic_step0":
                agg = tr["aggregate"]
                ep_sum[pname] = {
                    "kind": "stochastic_step0_8seeds",
                    "sigma_init": tr["sigma_init"],
                    "sla_mean": agg["sla_final"]["mean"], "sla_std": agg["sla_final"]["std"],
                    "sla_min": agg["sla_final"]["min"], "sla_max": agg["sla_final"]["max"],
                    "pillars_mean": {k: agg["pillars_final"][k]["mean"] for k in PILLAR_KEYS},
                    "pillars_std": {k: agg["pillars_final"][k]["std"] for k in PILLAR_KEYS},
                    "r_global_slice_mean": agg["r_global_slice_mean"],
                    "G_t_slice_mean_gamma_train": agg["G_t_slice_mean_of_seed_means"]["gamma_train"],
                    "G0_mean_gamma_train": agg["G0_mean"]["gamma_train"],
                }
            else:
                ep_sum[pname] = {
                    "kind": tr["kind"],
                    "sla_final": tr["sla_final"],
                    "pillars_final": tr["pillars_final"],
                    "rb_exec_stats": tr["rb_exec_stats"],
                    "rb_base_all_zero": tr["rb_base_stats"]["all_zero"],
                    "r_global_slice": tr["r_global_slice"],
                    "r_global_slice_sum": sum(tr["r_global_slice"].values()),
                    "G0_gamma_train": tr["returns"]["gammas"]["gamma_train"]["G0_full_episode"],
                    "G_t_slice_mean_gamma_train": tr["returns"]["gammas"]["gamma_train"]["G_t_slice_mean"],
                    "sum_check": {"sum_r": tr["checks"]["sum_r_global"],
                                  "neg_sla": tr["checks"]["neg_sla_final"],
                                  "diff": tr["checks"]["sum_r_minus_neg_sla"],
                                  "abs_diff": tr["checks"]["sum_r_minus_neg_sla_abs"]},
                }
        summary["episodes"][ename] = ep_sum

    # headline sign comparisons at gamma_train (=1.0), primary pair per episode
    def headline(pair, label="gamma_train"):
        block = pair[label]
        return {
            "gamma": block["gamma"],
            "G0_diff_hi_minus_lo": block["G0_diff_hi_minus_lo"],
            "per_slice_diff_G_t": {s: block["per_slice"][s]["diff_G_t_hi_minus_lo"]
                                    for s, _lo, _hi in SLICES},
            "per_slice_diff_r_sum": {s: block["per_slice"][s]["diff_r_sum_hi_minus_lo"]
                                      for s, _lo, _hi in SLICES},
            "all_slices_diff_negative": block["all_slices_diff_negative"],
            "all_slices_diff_positive": block["all_slices_diff_positive"],
            "has_flip": block["has_flip"],
            "flips_between_slices": block["flips_between_slices"],
            "convention_note": pair["convention_note"],
        }

    summary["sign_comparison_headline"] = {
        "Ep1_primary_rb0.35_minus_rb0": headline(sign_comparisons["Ep1"]["primary_rb0.35_minus_rb0"]),
        "Ep2_primary_rb0.20_minus_rb0": headline(sign_comparisons["Ep2"]["primary_rb0.20_minus_rb0"]),
        "Ep2_rb0.10_minus_rb0": headline(sign_comparisons["Ep2"]["extra_rb0.10_minus_rb0"]),
        "Ep2_rb0.20_minus_rb0.10": headline(sign_comparisons["Ep2"]["extra_rb0.20_minus_rb0.10"]),
        "Ep1_mu0.111_minus_rb0": headline(sign_comparisons["Ep1"]["extra_mu0.111_minus_rb0"]),
        "Ep2_mu0.111_minus_rb0": headline(sign_comparisons["Ep2"]["extra_mu0.111_minus_rb0"]),
    }

    all_det = [t for ename in ("Ep1", "Ep2") for pname, t in trajectories[ename].items()
               if pname != "stochastic_step0"]
    all_stoch = [trajectories[e]["stochastic_step0"]["per_seed"][str(s)]
                 for e in ("Ep1", "Ep2") for s in STOCH_SEEDS]
    every = all_det + all_stoch
    summary["checks"] = {
        "n_trajectories_total": len(every),
        "n_deterministic": len(all_det),
        "n_stochastic": len(all_stoch),
        "all_sum_check_pass_1e-9": all(t["checks"]["sum_check_pass_1e-9"] for t in every),
        "max_abs_sum_r_minus_neg_sla": float(max(t["checks"]["sum_r_minus_neg_sla_abs"] for t in every)),
        "all_sum_check_exact_zero": all(t["checks"]["sum_check_exact_zero"] for t in every),
        "max_abs_reward_telescoping_err": float(max(t["checks"]["max_abs_reward_telescoping_err"] for t in every)),
        "max_abs_conservation_err": float(max(t["conservation_err_max_abs"] for t in every)),
        "sla_equals_sum_pillars_max_abs": float(max(t["checks"]["sla_minus_sum_5pillars_abs"] for t in every)),
        "pillar_delta_plus_initial_minus_final_max_abs": float(max(
            abs(v) for t in every for v in t["checks"]["pillar_delta_plus_initial_minus_final"].values())),
        "rpq_rb_base_all_zero_both_episodes": bool(
            trajectories["Ep1"]["rpq_rb0"]["rb_base_stats"]["all_zero"] and
            trajectories["Ep2"]["rpq_rb0"]["rb_base_stats"]["all_zero"]),
        "rb_base_all_zero_all_trajectories": bool(all(t["rb_base_stats"]["all_zero"] for t in every)),
        "n_steps_all_1310": bool(all(t["n_macro_steps"] == MACRO_STEPS for t in every)),
        "all_episodes_val_n6_locked_false": bool(all(
            d["meta"]["split"] == "val_N6" and d["meta"]["locked"] is False
            for d in episodes_desc.values())),
        "rpq_receipt_crosscheck": xcheck,
    }

    cur_end, peak_end = rss_mb()
    wall_total = time.time() - t_all0
    doc = {
        "title": "V2.1.2b Wave1 Track2 reward replay: deterministic/stochastic policy return-to-go, slice reward mass, terminal counterfactual, T=128 horizon",
        "worker": "bf-work-impl-a",
        "mode": "read-only replay (no training updates; deterministic + stochastic step-0 rollouts only)",
        "output_path": str(OUT_PATH),
        "method": {
            "env": "VecEdgeEnv(E=1, n_max=64, ticks=6550) reset_from_v1_paths; exact unified kernel (K_MACRO=5, 1310 macro steps)",
            "reward_source": "env.step() returned reward = -(SLA_v3_t - SLA_v3_{t-1}) (VecEdgeEnv._macro_outputs)",
            "slices": [
                {"name": n, "t_start": lo, "t_end": hi, "n_bins": hi - lo + 1,
                 "macro_start": (lo - 1) * MACROS_PER_BIN + 1,
                 "macro_end": hi * MACROS_PER_BIN,
                 "ticks_start": (lo - 1) * MACROS_PER_BIN * K_MACRO,
                 "ticks_end": hi * MACROS_PER_BIN * K_MACRO}
                for n, lo, hi in SLICES],
            "slice_unit_note": "step t = 10 K=5 macro steps = 50 ticks = 5.0 s; 131 bins x 10 = 1310 macros = 6550 ticks = 655 s",
            "returns_definition": "G_t(gamma) = sum_{k=t}^{131} gamma^{k-t} r_global_k, averaged over t in each slice; G_0 full-episode = sum_{k=1}^{131} gamma^{k-1} r_global_k = G_1; gamma applied per 131-bin step",
            "pillar_metrics_note": (
                "Pillars are the running cumulative metrics from unified_batch.metrics(): "
                "pillar_fresh, pillar_back, pillar_plr_off, pillar_plr_on, pillar_undel, "
                "pillar_plr_total = off+on. Per-slice pillar deltas are boundary differences "
                "of these running metrics (captured at every 10th macro from env.step info), "
                "so sum of deltas telescopes to final pillar minus initial pillar; they are "
                "not independent per-slice incremental damage allocations because the pillar "
                "metrics are episode-cumulative averages."),
            "deterministic_rb": "delta_rb = executed_rb - 0.20 passed to env.step; dn=db=0",
            "stochastic_step0": (
                "per macro step z ~ N(rb_base + 0, sigma_init), executed rb = clip(z, 0, 0.45), "
                "delta_rb = rb - 0.20, dn=db=0; sigma_init read from current trainer PPONet "
                "default log_std_rb (-1.2 => exp=0.301194190979); 8 seeds (0..7) per episode"),
            "no_synthetic": "REAL trace CSVs only; procedural_gen never imported; no fallback",
            "no_locked_splits": "val_N6 only; EV.assert_no_test_path + local FORBIDDEN token guard on every episode path",
            "torch_rss_note": ("trainer GAMMA / PPONet default log_std_rb read by importing the "
                               "current trainer in a short subprocess so this replay process stays "
                               "below 300 MB RSS; values cross-checked against AST literals"),
        },
        "trainer_reference": trainer,
        "episodes": episodes_desc,
        "trajectories": trajectories,
        "sign_comparisons": sign_comparisons,
        "terminal_only_counterfactual": cf_agg,
        "trainer_horizon_view": trainer_horizon_view,
        "summary": summary,
        "rss_peak_mb": round(_peak_mb[0], 2),
        "rss_end_mb": round(cur_end, 2),
        "wall_s": round(wall_total, 2),
        "exit_status": "OK",
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"[v212b] WROTE {OUT_PATH} wall={wall_total:.2f}s rss_peak={_peak_mb[0]:.1f}MB rss_end={cur_end:.1f}MB", flush=True)
    print("[v212b] summary:", json.dumps({
        "Ep1_rb0_SLA": trajectories["Ep1"]["rpq_rb0"]["sla_final"],
        "Ep1_rb0.20_SLA": trajectories["Ep1"]["static_rb0.20"]["sla_final"],
        "Ep1_rb0.35_SLA": trajectories["Ep1"]["static_rb0.35"]["sla_final"],
        "Ep1_stoch_SLA_mean": trajectories["Ep1"]["stochastic_step0"]["aggregate"]["sla_final"]["mean"],
        "Ep2_rb0_SLA": trajectories["Ep2"]["rpq_rb0"]["sla_final"],
        "Ep2_rb0.10_SLA": trajectories["Ep2"]["static_rb0.10"]["sla_final"],
        "Ep2_rb0.20_SLA": trajectories["Ep2"]["static_rb0.20"]["sla_final"],
        "Ep2_stoch_SLA_mean": trajectories["Ep2"]["stochastic_step0"]["aggregate"]["sla_final"]["mean"],
        "all_sum_check_pass_1e-9": summary["checks"]["all_sum_check_pass_1e-9"],
        "max_abs_sum_diff": summary["checks"]["max_abs_sum_r_minus_neg_sla"],
        "rb_base_all_zero_both": summary["checks"]["rpq_rb_base_all_zero_both_episodes"],
        "terminal_cf_all_equal": cf_agg["all_t_equal_expected_every_trajectory"],
        "wall_s": round(wall_total, 2), "rss_peak_mb": round(_peak_mb[0], 1),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
