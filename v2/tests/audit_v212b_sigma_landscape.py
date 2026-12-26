"""V2.1.2b Wave1 Track3 M3: sigma landscape + empirical REINFORCE / Tobit entropy gradients.

Read-only w.r.t. all existing code. Writes ONLY the JSON report (default
v2/reports/v212b_m3_sigma.json). No training updates. No locked splits: only
val episodes are touched and every referenced path is checked against the
forbidden-token guard.

What this script measures (Val only, zero training updates):

  Episodes (Cond A, N=6):
    Ep1 = data/traces/v35_val_N6_derated/ep000
    Ep2 = data/traces/v35_val_N6_faulty/ep001

  Policy under test: mu_rb = 0 with Rule-Proactive-Queue base rb_base_t from
  the causal observer (`eval_val_v2.obs_from_env` -> `rb_base.rb_base_np`) at
  every macro step, latent Z_t ~ N(rb_base_t + mu_rb, sigma), executed
  r_b = clip(Z_t, 0, 0.45), delta_rb = r_b - 0.20 into the unified V1-exact
  kernel, delta_n = delta_b = 0. On both episodes under Cond A the buffer is
  unbounded (b_cap = 0) and telemetry is ideal, so rb_base_t == 0 at every
  step (asserted and reported). Z_t is then an i.i.d. N(mu_rb, sigma) stream
  and the censoring at 0 inflates the executed mean r_b even at mu_rb = 0.

  PART 1 - sigma sweep {0.03, 0.07, 0.12, 0.20, 0.35, actual_init}:
    16 seeds x Ep1/Ep2 x 6550 ticks (1310 macro steps). Report mean executed
    r_b, P(rb == 0), mean/std SLA_v3, mean fresh pillar, mean undel pillar
    (final env._ub.metrics), analytic censored-mean cross-check, and whether
    Ep2 high-sigma mean SLA lands in the 240-255 plateau.

  PART 2 - empirical gradients wrt mu_rb at mu = 0, 32 seeds per episode,
    sigma in {actual_init, 0.10}. z_t and rb_base_t are stored per step and
    scored offline. Score = d/dmu log p_tobit(z_t | m = rb_base_t + mu, sigma)
    at mu = 0 with the trainer's classification on z (z <= 0 lower atom,
    z >= 0.45 upper atom, else interior):
      lower:    -phi(m/sigma) / (sigma * Phi(-m/sigma))          [m = rb_base]
      interior: (z - m) / sigma^2
      upper:    +phi((m-0.45)/sigma) / (sigma * Phi((m-0.45)/sigma))
    (phi symmetric; verified against torch autograd on the trainer's exact
    `_tobit_rb_logp_ent` in an isolated helper subprocess).
    Estimators:
      (a) true episode-return REINFORCE: mean_s[(-SLA_s - baseline) * sum_t score_t],
          baseline = mean_s(-SLA_s); centered & uncentered; per-macro-step /1310
          (and literal /131 as written in the dispatch).
      (b) per-step discounted return: mean_{s,t}[(G_t^gamma - baseline_t)*score_t],
          G_t^gamma = sum_{k>=t} gamma^{k-t} r_k, r_k = -(SLA_k - SLA_{k-1}) env
          step rewards (telescopes to -SLA), gamma = trainer GAMMA, baseline_t =
          mean_s G_t; plus uncentered variant.
      (c) same as (b) with gamma = 1.0 explicitly (identical to (b) when the
          trainer GAMMA is 1.0).
      (d) Tobit entropy term: dH/dmu at mu = 0, rb_base = 0 for sigma in
          {actual_init, 0.10} via torch autograd on trainer's exact
          `train_recurrent_ppo._tobit_rb_logp_ent`, scaled by -ent_coef as in
          the trainer loss (`loss = ... + pg_rb - ent_coef * ent_rb_mb`), for
          ent_coef = 0.0015 (init) and 0.0005 (end).

  Sign convention: grad = dJ/dmu with J = E[-SLA_v3] (ascent direction for mu).
  A positive per-step value means increasing mu_rb improves the objective;
  the gradient-descent update is mu <- mu - lr * dL/dmu, and because the loss
  is -A*score - ent_coef*H, ascent on the entropy term is +ent_coef*dH/dmu.

Memory / runtime design:
  * UnifiedBatch per-env workspace for an N=6, T=6550 episode is ~113 MB
    (532k arrival units). To keep the main process peak RSS < 300 MB the
    episode is stepped in chunks of E_CHUNK = 2 slots; each chunk is one
    (episode, sigma, 2-seed) rollout, the env workspace is reused across
    chunks (`_reuse_ub`), and per-seed arrays are tiny.
  * `import torch` alone costs ~427 MB RSS in this venv, so the torch-only
    helper (trainer sigma, entropy autograd, score-formula cross-check) runs
    in a short-lived child process (`--torch-helper`); its own RSS is reported
    separately. The main process never imports torch.
  * No `reset_from_v1_paths` CSV re-parse per rollout: episode data are parsed
    once and a cached-spec reset mirrors `VecEdgeEnv.reset_from_v1_paths`
    (verified by hashing the configured kernel state before/after).

Run: .venv_rl\\Scripts\\python.exe v2/tests/audit_v212b_sigma_landscape.py
"""
import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", str(min(4, os.cpu_count() or 1)))

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/models", "v2/eval", "v2/train", "v2/gen", "ml/env"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

OUT_DEFAULT = ROOT / "v2" / "reports" / "v212b_m3_sigma.json"
TICKS = 6550
K_MACRO = 5
NSTEPS = TICKS // K_MACRO            # 1310 macro steps per episode
RB_LO, RB_HI = 0.0, 0.45             # Tobit censoring bounds on Z (trainer RB_LO/RB_HI)
RB_NOM = 0.20                        # env expects delta_rb = rb - 0.20
E_CHUNK = 2                          # env slots per chunk (RSS budget)
N_SEEDS_SWEEP = 16
N_SEEDS_GRAD = 32
SWEEP_SIGMAS = (("0.03", 0.03), ("0.07", 0.07), ("0.12", 0.12),
                ("0.20", 0.20), ("0.35", 0.35))   # actual_init appended at runtime
GRAD_SIGMAS = (("actual_init", None), ("0.10", 0.10))
SEED_BASE = 0x212B                   # 8491 (fixed SeedSequence root)
STREAM_SWEEP, STREAM_GRAD = 1, 2     # disjoint RNG streams (sweep != gradient rollouts)
EPISODES = (
    {"id": "Ep1", "ep_idx": 1, "suite": "v35_val_N6_derated", "ep": "ep000", "cond": "A"},
    {"id": "Ep2", "ep_idx": 2, "suite": "v35_val_N6_faulty", "ep": "ep001", "cond": "A"},
)
FORBIDDEN_TOKENS = ("test_n6", "test_n32", "test_n64", "test_n100", "crossnode",
                    "ghent", "iot_sensor_test", "v35_test", "v35_crossnode", "v35_ghent")

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_ERFC = np.frompyfunc(math.erfc, 1, 1)

# --------------------------------------------------------------------------- RSS
_PEAK_MB = [0.0]


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakPagefileUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def rss_mb():
    """Current working-set MB (Windows); updates _PEAK_MB with process peak."""
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        ps = ctypes.windll.psapi
        ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        ps.GetProcessMemoryInfo.restype = ctypes.c_int
        p = _PMC()
        p.cb = ctypes.sizeof(p)
        if ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb):
            _PEAK_MB[0] = max(_PEAK_MB[0], p.PeakWorkingSetSize / 1e6)
            return float(p.WorkingSetSize / 1e6)
    except Exception:
        pass
    return float("nan")


def peak_rss_mb():
    return float(_PEAK_MB[0])


# ----------------------------------------------------------------- math helpers
def _log_ndtr_np(x):
    """log Phi(x) for a float64 array (erfc path; asymptotic tail below -6)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty(x.shape, dtype=np.float64)
    big = x > -6.0
    if big.any():
        xb = x[big]
        c = 0.5 * np.asarray(_ERFC(-xb / _SQRT2), dtype=np.float64)
        out[big] = np.log(c)
    small = ~big
    if small.any():
        xs = -x[small]
        inv = 1.0 / (xs * xs)
        out[small] = (-0.5 * xs * xs - np.log(xs) - _LOG_SQRT_2PI
                      + np.log(np.maximum(1e-300, 1.0 - inv + 3.0 * inv * inv)))
    return out


def tobit_score_wrt_mu(z, m, sigma):
    """Score d/dmu log p_tobit(z | m = rb_base + mu, sigma) at mu = 0.

    `m` is rb_base at mu = 0 (since dm/dmu = 1). Classification matches
    train_recurrent_ppo._tobit_rb_logp_ent: lower atom z <= 0, upper atom
    z >= 0.45, interior otherwise.

      lower    logp = log Phi(-m/sigma),  d/dm = -phi(m/sigma) / (sigma Phi(-m/sigma))
      interior logp = -0.5 ((z-m)/sigma)^2 - log sigma - c, d/dm = (z-m)/sigma^2
      upper    logp = log Phi((m-0.45)/sigma), d/dm = phi((m-0.45)/sigma) / (sigma Phi((m-0.45)/sigma))
    """
    zb, mb = np.broadcast_arrays(np.asarray(z, dtype=np.float64),
                                 np.asarray(m, dtype=np.float64))
    sigma = float(sigma)
    assert sigma > 0.0
    score = np.empty(zb.shape, dtype=np.float64)
    low = zb <= RB_LO
    high = zb >= RB_HI
    mid = ~(low | high)
    if low.any():
        u = mb[low] / sigma
        log_mag = (-0.5 * u * u - _LOG_SQRT_2PI) - _log_ndtr_np(-u) - math.log(sigma)
        score[low] = -np.exp(log_mag)
    if high.any():
        v = (mb[high] - RB_HI) / sigma
        log_mag = (-0.5 * v * v - _LOG_SQRT_2PI) - _log_ndtr_np(v) - math.log(sigma)
        score[high] = np.exp(log_mag)
    if mid.any():
        score[mid] = (zb[mid] - mb[mid]) / (sigma * sigma)
    return score


def _closed_score_scalar(m, z, sigma):
    return float(tobit_score_wrt_mu(np.array([z]), np.array([m]), sigma)[0])


def _normal_cdf(x):
    return 0.5 * math.erfc(-x / _SQRT2)


def _normal_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _analytic_clip_mean(sigma, b=RB_HI):
    """E[clip(N(0, sigma^2), 0, b)] = sigma(phi(0)-phi(b/sigma)) + b*(1-Phi(b/sigma))."""
    return sigma * (_normal_pdf(0.0) - _normal_pdf(b / sigma)) + b * (1.0 - _normal_cdf(b / sigma))


# ------------------------------------------------------------------ path guards
def assert_no_forbidden(path):
    s = str(path).replace("\\", "/").lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in s:
            raise ValueError(f"forbidden locked split path: {path}")


def resolve_episode(ep):
    p = (ROOT / "data" / "traces" / ep["suite"] / ep["ep"])
    assert p.is_dir(), f"episode dir missing: {p}"
    assert_no_forbidden(p)
    import eval_val_v2 as EV
    EV.assert_no_test_path(p)
    rel = str(p.relative_to(ROOT)).replace("\\", "/").lower()
    rel_after_traces = rel.split("traces/", 1)[-1]
    for tok in FORBIDDEN_TOKENS:
        assert tok not in rel_after_traces, f"locked token {tok} in {rel}"
    assert "_val_" in rel, rel
    return p


# ------------------------------------------------------------- torch subprocess
def _find_line(lines, token, occurrence=0, also=()):
    hits = [i for i, l in enumerate(lines) if token in l and all(t in l for t in also)]
    if len(hits) > occurrence:
        return {"line": hits[occurrence] + 1, "text": lines[hits[occurrence]].strip()}
    return None


def _parse_cli_default(lines, flag, fallback):
    for l in lines:
        if flag in l:
            m = re.search(r"default\s*=\s*([0-9.eE+-]+)", l)
            if m:
                return float(m.group(1)), _find_line(lines, flag)
    return float(fallback), None


def torch_helper():
    """Child-process helper: trainer defaults, entropy autograd, score check."""
    t0 = time.time()
    import torch
    import train_recurrent_ppo as T

    src_path = ROOT / "v2" / "train" / "train_recurrent_ppo.py"
    lines = src_path.read_text(encoding="utf-8", errors="replace").splitlines()
    citations = {
        "gamma_module_default": _find_line(lines, "GAMMA = 1.0") or _find_line(lines, "GAMMA = "),
        "gamma_gae_lambda": _find_line(lines, "LAMBDA = "),
        "pponet_log_std_rb_default": _find_line(lines, "log_std_rb=-1.2"),
        "cli_log_std_rb_default": _find_line(lines, "--log-std-rb"),
        "log_std_rb_param": _find_line(lines, "self.log_std_rb = nn.Parameter"),
        "stds_clamp_exp": _find_line(lines, "self.log_std_rb.clamp("),
        "tobit_logp_ent_def": _find_line(lines, "def _tobit_rb_logp_ent"),
        "tobit_logp_ent_branches": _find_line(lines, "torch.where(z <= RB_LO"),
        "ent_rb_mb": _find_line(lines, "ent_rb_mb = (fe[", 0),
        "loss_entropy_term": _find_line(lines, "- ent_coef * ent_rb_mb"),
        "cli_ent_start": _find_line(lines, "--ent-start"),
        "cli_ent_end": _find_line(lines, "--ent-end"),
        "lr0": _find_line(lines, "LR0 = 1e-3") or _find_line(lines, "LR0 = "),
        "log_std_rb_clamp_consts": _find_line(lines, "LOG_STD_RB_MIN"),
    }
    assert citations["tobit_logp_ent_def"] is not None, "trainer _tobit_rb_logp_ent not found"
    assert citations["loss_entropy_term"] is not None, "trainer entropy loss term not found"

    ent_start, line_es = _parse_cli_default(lines, "--ent-start", 0.0015)
    ent_end, line_ee = _parse_cli_default(lines, "--ent-end", 0.0005)

    torch.manual_seed(0)
    net = T.PPONet("full")
    with torch.no_grad():
        log_std_rb_init = float(net.log_std_rb.detach().reshape(-1)[0])
        std_rb_t = net.stds()[0]
        actual_sigma = float(std_rb_t.reshape(-1)[0])
    del net
    gc.collect()

    header = {
        "trainer_file": "v2/train/train_recurrent_ppo.py",
        "actual_init_sigma": actual_sigma,
        "log_std_rb_init": log_std_rb_init,
        "exp_log_std_rb_init_f64": math.exp(-1.2),
        "identity_check_abs_diff": abs(actual_sigma - math.exp(log_std_rb_init)),
        "log_std_rb_clamp": [float(T.LOG_STD_RB_MIN), float(T.LOG_STD_RB_MAX)],
        "gamma_train": float(T.GAMMA),
        "gae_lambda_train": float(T.LAMBDA),
        "LR0": float(T.LR0),
        "ent_coef_init": float(ent_start),
        "ent_coef_end": float(ent_end),
        "ent_arg_lines": {"ent_start": line_es, "ent_end": line_ee},
        "citations": citations,
        "actual_init_sigma_derivation": (
            "exp(log_std_rb_init) with PPONet default log_std_rb=-1.2 "
            "(v2/train/train_recurrent_ppo.py PPONet.__init__; CLI --log-std-rb default=-1.2); "
            "stds() clamps to [LOG_STD_RB_MIN=-1.80, LOG_STD_RB_MAX=-0.55] (no clamp applied at -1.2). "
            "Value read directly from PPONet('full').stds()[0] of the current trainer module."),
    }

    # ---- (d) Tobit entropy gradient via autograd on the trainer's exact function
    def _ent_grad(sigma):
        sg = torch.tensor([float(sigma)], dtype=torch.float64)
        m = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        z0 = torch.zeros(1, dtype=torch.float64)
        _, ent = T._tobit_rb_logp_ent(m, z0, sg)
        g, = torch.autograd.grad(ent.sum(), m)
        # entropy does not depend on z (only on m, sigma): verify
        _, ent_z = T._tobit_rb_logp_ent(m.detach(), torch.tensor([1.234], dtype=torch.float64), sg)
        # finite-difference cross-check on m
        eps = 1e-5
        _, ep = T._tobit_rb_logp_ent(torch.tensor([eps], dtype=torch.float64), z0, sg)
        _, em = T._tobit_rb_logp_ent(torch.tensor([-eps], dtype=torch.float64), z0, sg)
        fd = float(((ep - em) / (2.0 * eps)).item())
        gval = float(g.item())
        return {
            "sigma": float(sigma),
            "H_at_m0": float(ent.item()),
            "dH_dmu_m0_rb_base0": gval,
            "finite_diff_dH_dm": fd,
            "finite_diff_abs_err": abs(gval - fd),
            "entropy_z_independent": bool(abs(float(ent_z.item()) - float(ent.item())) < 1e-12),
        }

    def _ent_block(sigma):
        base = _ent_grad(sigma)
        gval = base["dH_dmu_m0_rb_base0"]
        by_coef = {}
        for label, ec in (("ent_coef_init", float(ent_start)), ("ent_coef_end", float(ent_end))):
            asc = ec * gval
            by_coef[label] = {
                "ent_coef": ec,
                "ascent_grad_contribution_dJ_dmu_per_step": asc,
                "loss_grad_term_dL_dmu": -ec * gval,
                "gradient_descent_delta_mu_per_unit_lr": asc,
                "delta_mu_at_LR0_per_step_raw_gradient": asc * float(T.LR0),
                "sign": "+" if asc > 0 else ("-" if asc < 0 else "0"),
                "ascent_direction": "increase_mu" if asc > 0 else ("decrease_mu" if asc < 0 else "none"),
            }
        base["by_ent_coef"] = by_coef
        return base

    actual_sigma = float(actual_sigma)
    ent_by_sigma = {
        "actual_init": _ent_block(actual_sigma),
        "0.10": _ent_block(0.10),
    }
    supp_sigmas = [0.03, 0.07, 0.12, 0.20, 0.35, actual_sigma]
    supp = []
    for s in supp_sigmas:
        e = _ent_grad(s)
        supp.append({"sigma": s, "H_at_m0": e["H_at_m0"], "dH_dmu_m0_rb_base0": e["dH_dmu_m0_rb_base0"],
                     "label": "actual_init" if abs(s - actual_sigma) < 1e-15 else f"{s:.2f}"})

    entropy_term = {
        "function": "train_recurrent_ppo._tobit_rb_logp_ent(m, z, sigma) [v2/train/train_recurrent_ppo.py "
                    "lines 131-154]; torch autograd d(ent)/dm",
        "evaluated_at": {"mu": 0.0, "rb_base": 0.0, "m": 0.0,
                         "z": "irrelevant for entropy (verified z-independent)"},
        "dH_dmu_equals_dH_dm": "m = rb_base + mu, dm/dmu = 1 => dH/dmu = dH/dm",
        "loss_sign_convention": (
            "trainer.update loss = ... + (pg_rb - ent_coef * ent_rb_mb) + ... (negative entropy in loss); "
            "gradient descent on loss: delta_mu = -lr * dL/dmu = -lr * (-ent_coef * dH/dmu) = "
            "+lr * ent_coef * dH/dmu. Ascent-gradient contribution of the entropy bonus is "
            "+ent_coef * dH/dmu (maximizes entropy)."),
        "by_sigma": ent_by_sigma,
        "supplementary_all_sweep_sigmas": supp,
    }

    # ---- closed-form score vs trainer's exact logp autograd on a grid
    grid_m = (0.0, 0.05, 0.20, 0.35)
    grid_z = (-0.20, -1e-9, 0.0, 1e-9, 0.10, 0.449999, 0.45, 0.450001, 0.80)
    grid_sigma = (actual_sigma, 0.10)
    max_abs = 0.0
    max_rel = 0.0
    worst = None
    n_pts = 0

    def _autograd_lp_grad(m, z, sigma):
        m_t = torch.tensor([float(m)], dtype=torch.float64, requires_grad=True)
        lp, _ = T._tobit_rb_logp_ent(m_t, torch.tensor([float(z)], dtype=torch.float64),
                                     torch.tensor([float(sigma)], dtype=torch.float64))
        g, = torch.autograd.grad(lp.sum(), m_t)
        return float(g.item())

    for sg in grid_sigma:
        for mm in grid_m:
            for zz in grid_z:
                ag = _autograd_lp_grad(mm, zz, sg)
                cf = _closed_score_scalar(mm, zz, sg)
                err = abs(cf - ag)
                rel = err / max(1.0, abs(ag))
                n_pts += 1
                if err > max_abs:
                    max_abs = err
                    worst = {"m": mm, "z": zz, "sigma": sg, "autograd": ag, "closed": cf}
                max_rel = max(max_rel, rel)

    score_check = {
        "closed_form": "tobit_score_wrt_mu() in this script",
        "reference": "torch.autograd.grad of train_recurrent_ppo._tobit_rb_logp_ent logp wrt m",
        "grid": {"m": list(grid_m), "z": list(grid_z), "sigma": list(grid_sigma)},
        "n_points": n_pts,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "worst_point": worst,
        "pass_lt_1e-8": bool(max_abs < 1e-8),
    }
    rss_now = rss_mb()
    return {
        "torch_version": torch.__version__,
        "trainer_header": header,
        "entropy_term": entropy_term,
        "score_formula_verification": score_check,
        "helper_wall_s": round(time.time() - t0, 2),
        "helper_rss_mb": round(rss_now, 1),
        "helper_rss_peak_mb": round(peak_rss_mb(), 1),
    }


def _run_torch_helper():
    cmd = [sys.executable, str(Path(__file__).resolve()), "--torch-helper"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"torch helper failed rc={p.returncode}\nSTDOUT:\n{p.stdout[-2000:]}\n"
                           f"STDERR:\n{p.stderr[-4000:]}")
    start = p.stdout.find("<<<TORCH_HELPER_JSON>>>")
    end = p.stdout.find("<<<END_TORCH_HELPER_JSON>>>")
    if start < 0 or end < 0 or end <= start:
        raise RuntimeError(f"torch helper markers missing; stdout tail: {p.stdout[-1000:]!r} "
                           f"stderr tail: {p.stderr[-1000:]!r}")
    payload = p.stdout[start + len("<<<TORCH_HELPER_JSON>>>"):end].strip()
    res = json.loads(payload)
    res["helper_subprocess_wall_s"] = round(wall, 2)
    return res


# ----------------------------------------------------------- kernel interaction
def load_ep_data(path):
    from backfill_twin import load_capacity, load_episode
    meta, ts, outages = load_episode(str(path))
    capv = load_capacity(str(path))
    return {"meta": meta, "ts": ts, "outages": outages, "capv": capv, "n": int(meta["num_edges"])}


def reset_env_cached(env, epdata, cond):
    """Mirror VecEdgeEnv.reset_from_v1_paths using already-parsed episode data."""
    import eval_val_v2 as EV
    kv = EV._cond_kw(cond)
    E = env.E
    env._reset_compat_arrays()
    specs = []
    n = epdata["n"]
    for e in range(E):
        env.active_n[e] = n
        env.node_mask[e, :n] = 1
        env.b_cap[e] = int(kv.get("edge_buffer_capacity", 0))
        env.condB[e] = 1 if str(kv.get("control_plane_mode", "ideal")) == "imperfect" else 0
        env.delay_ticks[e] = int(kv.get("telemetry_delay_ticks", 0))
        env.loss_pct[e] = int(kv.get("telemetry_loss_pct", 0))
        specs.append(dict(
            timestamps=epdata["ts"], outages=epdata["outages"], capacity=epdata["capv"],
            n_edges=n, seed=0, mode_imp=int(env.condB[e]),
            delay_ticks=int(kv.get("telemetry_delay_ticks", 0)),
            loss_pct=int(kv.get("telemetry_loss_pct", 0)),
            grant_delay_ticks=int(kv.get("grant_delay_ticks", 0)),
            buffer_cap=int(kv.get("edge_buffer_capacity", 0)),
            coupled_stall=bool(kv.get("coupled_stall", False)),
            ttl_s=float(kv.get("packet_ttl_s", 0.0))))
    env._n_eff = max(1, min(env.n_max, int(max(int(x) for x in env.active_n))))
    env._ub = env._reuse_ub(E, env.ticks)
    env._ub.configure(specs)
    env.tick = 0
    env.done_flag[:] = 0
    env._sync_compat()


def kernel_state_hash(env):
    """Hash of configured pre-step kernel state (for reset-method parity)."""
    ub = env._ub
    h = hashlib.sha256()
    for name in ("ts_flat", "ts_off", "out_flat", "out_off", "base_tokens", "mode_imp",
                 "delay_ticks", "loss_pct", "grant_delay_s", "buffer_cap", "stall_flag", "ki"):
        a = np.ascontiguousarray(getattr(ub, name))
        h.update(name.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    for name in ("active_n", "node_mask", "b_cap", "condB", "delay_ticks", "loss_pct"):
        a = np.ascontiguousarray(getattr(env, name))
        h.update(name.encode())
        h.update(a.tobytes())
    h.update(str((ub.n_max, ub.ticks, ub.max_tokens, ub.m1)).encode())
    return h.hexdigest()


def sla_fast(ub, e):
    """Exact SLA_v3 of UnifiedBatch.metrics(e) minus the unused `left` count.

    Same expressions/order as unified_batch.UnifiedBatch.metrics (lines
    426-471). p95 uses order-statistic selection (np.partition at the same
    sorted index) instead of np.sort on the full 12000-slot reservoir; verified
    bit-equal to metrics()['slaV3'] on every rollout end (and per step in dev).
    """
    from unified_batch import KI_DROP_OFFLINE, KI_DROP_ONLINE
    si, sf = ub.summ_i[e], ub.summ_f[e]
    gen_new, gen_back = int(si[1]), int(si[2])
    deliv_new, deliv_back = int(si[3]), int(si[4])
    gen = gen_new + gen_back
    drop_off = int(ub.ki[e, KI_DROP_OFFLINE])
    drop_on = int(ub.ki[e, KI_DROP_ONLINE])
    new_mean = float(sf[0]) / deliv_new if deliv_new else 0.0
    back_mean = float(sf[1]) / deliv_back if deliv_back else 0.0
    pn = 0.0
    held = int(si[10])
    if held > 0:
        idx = int(math.floor(0.95 * (held - 1) + 0.5))
        pn = float(np.partition(ub.samples_new[e][:held], idx)[idx])
    pb = 0.0
    held = int(si[11])
    if held > 0:
        idx = int(math.floor(0.95 * (held - 1) + 0.5))
        pb = float(np.partition(ub.samples_back[e][:held], idx)[idx])
    back_deliv = (deliv_back / gen_back) if gen_back else 1.0
    fresh_rate = (int(si[21]) / deliv_new) if deliv_new else 0.0
    drain_mean = (float(ub.kf[e, 5]) / int(si[14])) if int(si[14]) else 0.0
    plr_off = (drop_off / gen) if gen else 0.0
    plr_on = (drop_on / gen) if gen else 0.0
    fresh = new_mean / 0.5 + pn / 2.0 + 25.0 * fresh_rate
    back = back_mean / 30.0 + pb / 60.0 + drain_mean / 30.0
    return fresh + back + 150.0 * plr_off + 150.0 * plr_on + 50.0 * (1.0 - back_deliv)


def _seed_rng(ep_idx, stream_id, sigma, seed_idx):
    ss = np.random.SeedSequence([SEED_BASE, int(ep_idx), int(stream_id),
                                 int(round(float(sigma) * 1_000_000)), int(seed_idx)])
    return np.random.default_rng(ss)


def rollout_chunk(env, epdata, sigma, ep_idx, stream_id, seed_indices, need_sla_trace):
    """One E_CHUNK-batched stochastic rollout at mu_rb = 0.

    Z_t ~ N(rb_base_t, sigma) per env/step (independent RNG stream per seed),
    executed r_b = clip(Z_t, 0, 0.45), delta_rb = r_b - 0.20, delta_n = delta_b = 0.
    """
    import eval_val_v2 as EV
    from rb_base import rb_base_np
    assert len(seed_indices) == env.E == E_CHUNK
    reset_env_cached(env, epdata, "A")
    ub = env._ub
    E, Ne = env.E, ub.n_max
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    zn = np.zeros((E, Ne))
    rngs = [_seed_rng(ep_idx, stream_id, sigma, si) for si in seed_indices]
    z_arr = np.zeros((NSTEPS, E))
    rb_arr = np.zeros((NSTEPS, E))
    re_arr = np.zeros((NSTEPS, E))
    sla_arr = np.zeros((NSTEPS, E)) if need_sla_trace else None
    nst = 0
    for t in range(NSTEPS):
        g, x = EV.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float64)
        rb0 = rb_base_np(g, x, mask)
        z = np.empty(E, dtype=np.float64)
        for e in range(E):
            z[e] = rb0[e] + float(sigma) * rngs[e].standard_normal()
        rb_ex = np.clip(z, RB_LO, RB_HI)
        z_arr[t] = z
        rb_arr[t] = rb0
        re_arr[t] = rb_ex
        ub.step(rb_ex - RB_NOM, zn, zn)
        env._advance_clock()
        if need_sla_trace:
            sla_arr[t] = np.array([sla_fast(ub, e) for e in range(E)])
        nst = t + 1
        if bool(env.done_flag.all()):
            break
    finals = []
    for e in range(E):
        m = ub.metrics(e)
        finals.append({
            "slaV3": float(m["slaV3"]),
            "pillar_fresh": float(m["pillar_fresh"]),
            "pillar_undel": float(m["pillar_undel"]),
            "pillar_back": float(m["pillar_back"]),
            "plr": float(m["plr"]),
            "conservation_err": float(m["conservation_err"]),
        })
    return {
        "nst": int(nst),
        "z": z_arr[:nst].copy(),
        "rb_base": rb_arr[:nst].copy(),
        "rb_exec": re_arr[:nst].copy(),
        "sla_trace": sla_arr[:nst].copy() if need_sla_trace else None,
        "finals": finals,
    }


# ------------------------------------------------------------------- part 1/2
def run_sigma_sweep(env, epdatas, sigmas):
    table = []
    checks = {"n_steps_min": NSTEPS, "n_steps_max": 0, "conservation_err_max": 0.0,
              "rb_base_abs_max": 0.0, "all_finite": True}
    for ep in EPISODES:
        epd = epdatas[ep["id"]]
        for label, sigma in sigmas:
            seeds = []
            for i0 in range(0, N_SEEDS_SWEEP, E_CHUNK):
                ids = [i0, i0 + 1]
                res = rollout_chunk(env, epd, sigma, ep["ep_idx"], STREAM_SWEEP, ids,
                                    need_sla_trace=False)
                checks["n_steps_min"] = min(checks["n_steps_min"], res["nst"])
                checks["n_steps_max"] = max(checks["n_steps_max"], res["nst"])
                checks["rb_base_abs_max"] = max(checks["rb_base_abs_max"],
                                                float(np.max(np.abs(res["rb_base"]))))
                for j, e in enumerate(range(E_CHUNK)):
                    m = res["finals"][e]
                    checks["conservation_err_max"] = max(checks["conservation_err_max"],
                                                         abs(m["conservation_err"]))
                    if not all(math.isfinite(v) for v in (m["slaV3"], m["pillar_fresh"],
                                                          m["pillar_undel"], m["pillar_back"])):
                        checks["all_finite"] = False
                    seeds.append({
                        "seed_idx": ids[j],
                        "mean_rb": float(res["rb_exec"][:, e].mean()),
                        "frac_rb_zero": float((res["rb_exec"][:, e] == 0.0).mean()),
                        "sla": m["slaV3"], "fresh": m["pillar_fresh"],
                        "undel": m["pillar_undel"], "back": m["pillar_back"], "plr": m["plr"],
                    })
            slas = np.array([s["sla"] for s in seeds])
            mean_rb = float(np.mean([s["mean_rb"] for s in seeds]))
            frac_zero = float(np.mean([s["frac_rb_zero"] for s in seeds]))
            an_rb = _analytic_clip_mean(sigma)
            row = {
                "ep": ep["id"], "sigma_label": label, "sigma": float(sigma),
                "n_seeds": len(seeds), "n_macro_steps": NSTEPS,
                "n_samples_mean_rb": int(len(seeds) * NSTEPS),
                "mean_rb": mean_rb,
                "frac_rb_zero": frac_zero,
                "analytic_mean_rb": float(an_rb),
                "mean_rb_abs_err": float(abs(mean_rb - an_rb)),
                "analytic_frac_rb_zero": 0.5,
                "frac_rb_zero_abs_err": float(abs(frac_zero - 0.5)),
                "mean_sla": float(slas.mean()),
                "std_sla": float(slas.std(ddof=1)),
                "min_sla": float(slas.min()),
                "max_sla": float(slas.max()),
                "median_sla": float(np.median(slas)),
                "mean_fresh": float(np.mean([s["fresh"] for s in seeds])),
                "mean_undel": float(np.mean([s["undel"] for s in seeds])),
                "mean_back": float(np.mean([s["back"] for s in seeds])),
                "mean_plr": float(np.mean([s["plr"] for s in seeds])),
                "in_240_255": bool(240.0 <= float(slas.mean()) <= 255.0),
                "per_seed_sla": [float(v) for v in slas],
            }
            table.append(row)
            print(f"[P1] {ep['id']} sigma={label:>11} ({sigma:.6f}) mean_rb={mean_rb:.4f} "
                  f"P0={frac_zero:.4f} SLA={row['mean_sla']:.2f}+-{row['std_sla']:.2f} "
                  f"fresh={row['mean_fresh']:.2f} undel={row['mean_undel']:.2f} "
                  f"rss={rss_mb():.0f}MB", flush=True)
    checks["all_nst_eq_1310"] = bool(checks["n_steps_min"] == NSTEPS and checks["n_steps_max"] == NSTEPS)
    checks["rb_base_zero"] = bool(checks["rb_base_abs_max"] == 0.0)
    return table, checks


def _discounted_returns(r, gamma):
    """G_t = sum_{k>=t} gamma^{k-t} r_k for r (S, T)."""
    if abs(float(gamma) - 1.0) < 1e-15:
        return np.cumsum(r[:, ::-1], axis=1)[:, ::-1]
    G = np.empty_like(r)
    acc = np.zeros(r.shape[0], dtype=np.float64)
    for t in range(r.shape[1] - 1, -1, -1):
        acc = r[:, t] + float(gamma) * acc
        G[:, t] = acc
    return G


def _mkrow(ep_id, sigma_label, sigma, estimator, formula, normalization,
           value_literal, value_total, se_total, extra=None):
    per_step = value_total / NSTEPS
    row = {
        "ep": ep_id, "sigma_label": sigma_label, "sigma": float(sigma),
        "estimator": estimator, "formula": formula, "normalization": normalization,
        "value_literal": float(value_literal),
        "value_total_dJ_dmu": float(value_total),
        "value_per_macro_step": float(per_step),
        "value_per_131_literal": float(value_total / 131.0),
        "se_total": float(se_total),
        "se_per_macro_step": float(se_total / NSTEPS),
        "sign": "+" if value_total > 0 else ("-" if value_total < 0 else "0"),
        "ascent_direction": "increase_mu" if value_total > 0 else (
            "decrease_mu" if value_total < 0 else "none"),
    }
    if extra:
        row.update(extra)
    return row


def compute_cell(ep_id, sigma_label, sigma, z, rb_base, rb_exec, sla_trace, sla_final, gamma_train):
    S, T = z.shape
    assert S == N_SEEDS_GRAD and T == NSTEPS, (S, T)
    rb_base_max = float(np.max(np.abs(rb_base)))
    score = tobit_score_wrt_mu(z, rb_base, sigma)
    sla_pre = np.concatenate([np.zeros((S, 1)), sla_trace[:, :-1]], axis=1)
    r = -(sla_trace - sla_pre)                       # env step rewards, telescoping to -SLA
    R = -sla_final                                   # true episode returns
    tel_metric = float(np.max(np.abs(r.sum(axis=1) - R)))
    tel_trace = float(np.max(np.abs(r.sum(axis=1) + sla_trace[:, -1])))
    trace_vs_metric = float(np.max(np.abs(sla_trace[:, -1] - sla_final)))
    G_gam = _discounted_returns(r, gamma_train)
    G_one = _discounted_returns(r, 1.0)
    G0_err = float(np.max(np.abs(G_gam[:, 0] - R)))
    s_sum = score.sum(axis=1)
    rows = []

    # (a) true episode-return REINFORCE
    base_a = float(R.mean())
    c_a = (R - base_a) * s_sum
    val_a = float(c_a.mean())
    se_a = float(c_a.std(ddof=1) / math.sqrt(S))
    c_a0 = R * s_sum
    val_a0 = float(c_a0.mean())
    se_a0 = float(c_a0.std(ddof=1) / math.sqrt(S))
    rows.append(_mkrow(ep_id, sigma_label, sigma, "a_true_return_centered",
                       "mean_s[(-SLA_s - baseline)*sum_t score_t], baseline=mean_s(-SLA_s)",
                       "per_episode_total", val_a, val_a, se_a))
    rows.append(_mkrow(ep_id, sigma_label, sigma, "a_true_return_uncentered",
                       "mean_s[-SLA_s * sum_t score_t]", "per_episode_total",
                       val_a0, val_a0, se_a0))

    # (b)/(c) per-step stepwise returns with per-step baseline + uncentered alternative
    def _stepwise(G, base_name, formula, gamma_val, extra):
        b_t = G.mean(axis=0)
        cs = ((G - b_t[None, :]) * score).mean(axis=1)
        val = float(cs.mean())
        se_step = float(cs.std(ddof=1) / math.sqrt(S))
        cs0 = (G * score).mean(axis=1)
        val0 = float(cs0.mean())
        se0_step = float(cs0.std(ddof=1) / math.sqrt(S))
        return [
            _mkrow(ep_id, sigma_label, sigma, base_name + "_centered", formula,
                   "mean_over_seeds_and_steps", val, val * NSTEPS, se_step * NSTEPS,
                   dict(extra, gamma=float(gamma_val))),
            _mkrow(ep_id, sigma_label, sigma, base_name + "_uncentered",
                   "mean_{s,t}[G_t^gamma * score_t] (no per-step baseline)",
                   "mean_over_seeds_and_steps", val0, val0 * NSTEPS, se0_step * NSTEPS,
                   dict(extra, gamma=float(gamma_val))),
        ]

    rows += _stepwise(
        G_gam, "b_stepwise_discounted",
        "mean_{s,t}[(G_t^gamma - baseline_t)*score_t], baseline_t=mean_s G_t, gamma=T.GAMMA",
        gamma_train, {})
    rows += _stepwise(
        G_one, "c_stepwise_gamma1",
        "mean_{s,t}[(G_t^1 - baseline_t)*score_t], baseline_t=mean_s G_t, gamma=1.0",
        1.0, {"identical_to_b": bool(abs(float(gamma_train) - 1.0) < 1e-12)})

    cell = {
        "ep": ep_id, "sigma_label": sigma_label, "sigma": float(sigma),
        "n_seeds": S, "n_macro_steps": T,
        "mean_sla": float(sla_final.mean()),
        "std_sla": float(sla_final.std(ddof=1)),
        "min_sla": float(sla_final.min()), "max_sla": float(sla_final.max()),
        "mean_rb": float(rb_exec.mean()),
        "frac_rb_zero": float((rb_exec == 0.0).mean()),
        "rb_base_abs_max": rb_base_max,
        "score_mean": float(score.mean()),
        "score_std": float(score.std()),
        "score_mean_over_se": float(score.mean() / (score.std() / math.sqrt(score.size))),
        "telescoping_err_vs_final_metrics": tel_metric,
        "telescoping_err_vs_sla_trace": tel_trace,
        "sla_trace_last_vs_metrics_err": trace_vs_metric,
        "G_gamma0_vs_total_return_err": G0_err,
        "per_seed_sla": [float(v) for v in sla_final],
    }
    return cell, rows


def run_gradients(env, epdatas, sigma_list, gamma_train):
    rows = []
    cells = []
    checks = {"n_steps_min": NSTEPS, "n_steps_max": 0, "conservation_err_max": 0.0,
              "telescoping_err_max": 0.0, "sla_trace_last_vs_metrics_err_max": 0.0,
              "rb_base_abs_max": 0.0, "score_abs_mean_max_over_se": 0.0,
              "G0_vs_return_err_max": 0.0, "all_finite": True}
    for ep in EPISODES:
        epd = epdatas[ep["id"]]
        for label, sigma in sigma_list:
            seeds_data = []
            for i0 in range(0, N_SEEDS_GRAD, E_CHUNK):
                ids = [i0, i0 + 1]
                res = rollout_chunk(env, epd, sigma, ep["ep_idx"], STREAM_GRAD, ids,
                                    need_sla_trace=True)
                checks["n_steps_min"] = min(checks["n_steps_min"], res["nst"])
                checks["n_steps_max"] = max(checks["n_steps_max"], res["nst"])
                assert res["nst"] == NSTEPS, f"early termination nst={res['nst']}"
                for j, e in enumerate(range(E_CHUNK)):
                    m = res["finals"][e]
                    checks["conservation_err_max"] = max(checks["conservation_err_max"],
                                                         abs(m["conservation_err"]))
                    if not all(math.isfinite(v) for v in (m["slaV3"], res["z"][:, e].sum(),
                                                          res["rb_exec"][:, e].sum())):
                        checks["all_finite"] = False
                    seeds_data.append({
                        "seed_idx": ids[j],
                        "z": res["z"][:, e].copy(),
                        "rb_base": res["rb_base"][:, e].copy(),
                        "rb_exec": res["rb_exec"][:, e].copy(),
                        "sla_trace": res["sla_trace"][:, e].copy(),
                        "sla_final": m["slaV3"],
                    })
            z = np.stack([s["z"] for s in seeds_data], axis=0)
            rb_base = np.stack([s["rb_base"] for s in seeds_data], axis=0)
            rb_exec = np.stack([s["rb_exec"] for s in seeds_data], axis=0)
            sla_trace = np.stack([s["sla_trace"] for s in seeds_data], axis=0)
            sla_final = np.array([s["sla_final"] for s in seeds_data], dtype=np.float64)
            cell, cell_rows = compute_cell(ep["id"], label, sigma, z, rb_base, rb_exec,
                                           sla_trace, sla_final, gamma_train)
            cells.append(cell)
            rows.extend(cell_rows)
            checks["telescoping_err_max"] = max(checks["telescoping_err_max"],
                                               cell["telescoping_err_vs_final_metrics"],
                                               cell["telescoping_err_vs_sla_trace"])
            checks["sla_trace_last_vs_metrics_err_max"] = max(
                checks["sla_trace_last_vs_metrics_err_max"], cell["sla_trace_last_vs_metrics_err"])
            checks["rb_base_abs_max"] = max(checks["rb_base_abs_max"], cell["rb_base_abs_max"])
            checks["score_abs_mean_max_over_se"] = max(checks["score_abs_mean_max_over_se"],
                                                       abs(cell["score_mean_over_se"]))
            checks["G0_vs_return_err_max"] = max(checks["G0_vs_return_err_max"],
                                                 cell["G_gamma0_vs_total_return_err"])
            for rw in cell_rows:
                if rw["estimator"] in ("a_true_return_centered", "b_stepwise_discounted_centered",
                                       "c_stepwise_gamma1_centered"):
                    print(f"[P2] {ep['id']} sigma={label:>11} {rw['estimator']:<32} "
                          f"total={rw['value_total_dJ_dmu']:+.4f} per_step={rw['value_per_macro_step']:+.5f} "
                          f"se_step={rw['se_per_macro_step']:.5f} dir={rw['ascent_direction']}",
                          flush=True)
    checks["all_nst_eq_1310"] = bool(checks["n_steps_min"] == NSTEPS and checks["n_steps_max"] == NSTEPS)
    checks["rb_base_zero"] = bool(checks["rb_base_abs_max"] == 0.0)
    return cells, rows, checks


# ------------------------------------------------------------- hypothesis rank
def build_ranking(report):
    ent = report["entropy_term"]
    p2 = report["part2_gradients"]
    p1 = report["part1_sigma_sweep"]
    mu_hyps = []

    for sig_label in ("actual_init", "0.10"):
        se = ent["by_sigma"][sig_label]
        for coef_label in ("ent_coef_init", "ent_coef_end"):
            c = se["by_ent_coef"][coef_label]
            asc = c["ascent_grad_contribution_dJ_dmu_per_step"]
            mu_hyps.append({
                "hypothesis": f"entropy_bonus_drift[{coef_label},sigma={sig_label}]",
                "mechanism": "tobit_entropy_gradient",
                "estimator": None,
                "ep": None,
                "sigma_label": sig_label,
                "sigma": se["sigma"],
                "value_per_macro_step_dJ_dmu": float(asc),
                "abs_magnitude": float(abs(asc)),
                "sign": "+" if asc > 0 else ("-" if asc < 0 else "0"),
                "ascent_direction": "increase_mu" if asc > 0 else "decrease_mu",
                "evidence": (f"dH/dmu(m=0,rb_base=0)={se['dH_dmu_m0_rb_base0']:.6g}; "
                             f"ent_coef={c['ent_coef']}; ascent grad = +ent_coef*dH/dmu"),
            })
    for row in p2["table"]:
        if row["estimator"] == "c_stepwise_gamma1_centered" and row.get("identical_to_b"):
            continue  # gamma_train == 1.0: c is the same estimator as b (kept in the table)
        if row["estimator"] in ("a_true_return_centered", "b_stepwise_discounted_centered",
                                "c_stepwise_gamma1_centered"):
            v = row["value_per_macro_step"]
            mu_hyps.append({
                "hypothesis": f"policy_gradient[{row['estimator']},{row['ep']},sigma={row['sigma_label']}]",
                "mechanism": ("reinforce_episode_return" if row["estimator"].startswith("a_")
                              else "reinforce_stepwise_return"),
                "estimator": row["estimator"],
                "ep": row["ep"],
                "sigma_label": row["sigma_label"],
                "sigma": row["sigma"],
                "value_per_macro_step_dJ_dmu": float(v),
                "abs_magnitude": float(abs(v)),
                "se_per_macro_step": float(row["se_per_macro_step"]),
                "sign": row["sign"],
                "ascent_direction": row["ascent_direction"],
                "evidence": f"{row['formula']}; SE(per step)={row['se_per_macro_step']:.5g}",
            })
    mu_hyps.sort(key=lambda d: -d["abs_magnitude"])
    for i, h in enumerate(mu_hyps, 1):
        h["rank"] = i

    sig_rows = []
    for ep_id in ("Ep1", "Ep2"):
        rows = [r for r in p1["table"] if r["ep"] == ep_id]
        base = next(r for r in rows if r["sigma_label"] == "0.03")
        for r in rows:
            if r["sigma_label"] == "0.03":
                continue
            d_sla = r["mean_sla"] - base["mean_sla"]
            d_rb = r["mean_rb"] - base["mean_rb"]
            sig_rows.append({
                "hypothesis": f"censor_inflation[{ep_id},sigma={r['sigma_label']}]",
                "mechanism": "clip_at_zero_mean_rb_inflation",
                "ep": ep_id, "sigma_label": r["sigma_label"], "sigma": r["sigma"],
                "mean_rb": r["mean_rb"],
                "mean_rb_minus_sigma003": float(d_rb),
                "mean_sla": r["mean_sla"],
                "delta_sla_pts_vs_sigma003": float(d_sla),
                "abs_delta_sla_pts": float(abs(d_sla)),
                "in_240_255": r["in_240_255"],
            })
    sig_rows.sort(key=lambda d: -d["abs_delta_sla_pts"])
    for i, h in enumerate(sig_rows, 1):
        h["rank"] = i

    return {
        "per_step_mu_drift_dJ_dmu": mu_hyps,
        "sigma_sla_effect_points": sig_rows,
        "note": ("Two unit families. `per_step_mu_drift_dJ_dmu` entries are all per-macro-step "
                 "ascent-gradient contributions dJ/dmu (J=E[-SLA]) and are directly comparable: "
                 "REINFORCE per-step values vs entropy-bonus contribution ent_coef*dH/dmu. "
                 "`sigma_sla_effect_points` entries are SLA_v3 point shifts at mu=0 from the "
                 "sigma sweep (clipping at 0 inflates executed mean r_b); SLA points are not "
                 "gradient units, so the families are ranked separately. The (c) gamma=1 rows are "
                 "omitted from the per-step list when identical to (b) because trainer GAMMA=1.0; "
                 "they remain in the gradients table."),
    }


# ------------------------------------------------------------------------ output
def _to_py(o):
    if isinstance(o, dict):
        return {str(k): _to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, float):
        return float(o)
    return o


def save_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_to_py(report), indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


# -------------------------------------------------------------------------- main
def run_main(args):
    t_start = time.time()
    out_path = Path(args.out).resolve()
    report = {
        "title": "V2.1.2b Wave1 Track3 M3 - sigma landscape + empirical REINFORCE / Tobit entropy drift",
        "worker": "bf-work-impl-b",
        "status": "RUNNING",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "episodes": [dict(ep, path=f"data/traces/{ep['suite']}/{ep['ep']}") for ep in EPISODES],
            "cond": "A",
            "ticks": TICKS, "k_macro": K_MACRO, "n_macro_steps": NSTEPS,
            "E_chunk": E_CHUNK,
            "mu_rb": 0.0, "rb_bounds": [RB_LO, RB_HI], "rb_nominal": RB_NOM,
            "n_seeds_sweep": N_SEEDS_SWEEP, "n_seeds_grad": N_SEEDS_GRAD,
            "seed_rule": ("per-seed numpy default_rng(SeedSequence([SEED_BASE, ep_idx, stream_id, "
                          "round(sigma*1e6), seed_idx])); SEED_BASE=0x212B; stream 1=sweep "
                          "(16 seeds), stream 2=gradient rollouts (32 seeds, independent of sweep)"),
            "forbidden_tokens": list(FORBIDDEN_TOKENS),
            "numpy_version": np.__version__,
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
        },
        "policy_definition": {
            "mu_rb": 0.0,
            "rb_base_t": "Rule-Proactive-Queue rb_base_np(obs_from_env) per macro step (causal shadow telemetry)",
            "latent": "Z_t ~ N(rb_base_t + mu_rb, sigma), i.i.d. per env/step",
            "executed": "rb_exec = clip(Z_t, 0.0, 0.45); delta_rb = rb_exec - 0.20 into unified kernel; delta_n = delta_b = 0",
            "state_independence_note": ("Both episodes under Cond A have b_cap=0 (unbounded buffer) and ideal "
                                        "telemetry, so rb_base_t == 0 at every step (asserted: rb_base_abs_max). "
                                        "Z_t is therefore an i.i.d. N(mu_rb, sigma) stream; the code still evaluates "
                                        "rb_base_np every step so the policy is the general causal one."),
        },
        "trainer_header": None,
        "torch_helper_meta": None,
        "entropy_term": None,
        "score_formula_verification": None,
        "part1_sigma_sweep": None,
        "part2_gradients": None,
        "ranked_causal_hypotheses": None,
        "invariants": None,
        "runtime": None,
    }
    report["_out_path"] = str(out_path)

    # 1) torch helper subprocess (trainer sigma, entropy autograd, score verification)
    helper = _run_torch_helper()
    report["trainer_header"] = helper["trainer_header"]
    report["entropy_term"] = helper["entropy_term"]
    report["score_formula_verification"] = helper["score_formula_verification"]
    report["torch_helper_meta"] = {
        "reason": ("'import torch' alone is ~427 MB RSS in .venv_rl (torch 2.6.0+cu126); the "
                   "trainer/autograd dependency is isolated in a child process so the rollout "
                   "process stays under the 300 MB RSS budget."),
        "torch_version": helper["torch_version"],
        "helper_wall_s": helper["helper_wall_s"],
        "helper_subprocess_wall_s": helper["helper_subprocess_wall_s"],
        "helper_rss_peak_mb": helper["helper_rss_peak_mb"],
    }
    actual_sigma = float(helper["trainer_header"]["actual_init_sigma"])
    gamma_train = float(helper["trainer_header"]["gamma_train"])
    assert 0.0 < actual_sigma < 1.0, actual_sigma
    assert helper["score_formula_verification"]["pass_lt_1e-8"], \
        f"closed-form score mismatch: {helper['score_formula_verification']}"
    print(f"[helper] actual_init_sigma={actual_sigma:.9f} gamma_train={gamma_train} "
          f"ent_coef={helper['trainer_header']['ent_coef_init']}->{helper['trainer_header']['ent_coef_end']} "
          f"score_check_max_err={helper['score_formula_verification']['max_abs_err']:.2e} "
          f"helper_peak={helper['helper_rss_peak_mb']:.0f}MB", flush=True)

    # 2) main-process env stack (no torch)
    import eval_val_v2 as EV
    from vec_edge_env import VecEdgeEnv

    epdatas = {}
    for ep in EPISODES:
        p = resolve_episode(ep)
        epdatas[ep["id"]] = load_ep_data(p)
        assert epdatas[ep["id"]]["n"] == 6, epdatas[ep["id"]]["n"]
    print(f"[setup] episodes parsed (N=6) rss={rss_mb():.0f}MB", flush=True)

    env = VecEdgeEnv(n_envs=E_CHUNK, n_max=64, ticks=TICKS)
    # reset-method parity check: VecEdgeEnv.reset_from_v1_paths vs cached-spec reset
    parity = {}
    for ep in EPISODES:
        p = ROOT / "data" / "traces" / ep["suite"] / ep["ep"]
        env.reset_from_v1_paths([(p, EV._cond_kw(ep["cond"]))] * E_CHUNK)
        h_ref = kernel_state_hash(env)
        reset_env_cached(env, epdatas[ep["id"]], ep["cond"])
        h_cached = kernel_state_hash(env)
        parity[ep["id"]] = {"hash_ref": h_ref, "hash_cached": h_cached,
                            "identical": bool(h_ref == h_cached)}
        assert h_ref == h_cached, f"reset parity FAIL {ep['id']}"
    print(f"[setup] reset parity={ {k: v['identical'] for k, v in parity.items()} } "
          f"rss={rss_mb():.0f}MB", flush=True)

    # 3) Part 1: sigma sweep
    sweep_sigmas = list(SWEEP_SIGMAS) + [("actual_init", actual_sigma)]
    t_p1 = time.time()
    table, checks_p1 = run_sigma_sweep(env, epdatas, sweep_sigmas)
    p1 = {
        "sigmas": [{"label": lab, "sigma": float(sig)} for lab, sig in sweep_sigmas],
        "n_seeds_per_cell": N_SEEDS_SWEEP,
        "n_macro_steps_per_rollout": NSTEPS,
        "table": table,
        "checks": checks_p1,
        "wall_s": round(time.time() - t_p1, 1),
    }
    ep2_rows = [r for r in table if r["ep"] == "Ep2"]
    high_labels = ("0.35", "actual_init")
    high = {r["sigma_label"]: r for r in ep2_rows if r["sigma_label"] in high_labels}
    reached = {k: bool(v["in_240_255"]) for k, v in high.items()}
    verdict = "YES" if all(reached.values()) else ("PARTIAL" if any(reached.values()) else "NO")
    max_ep2 = max(ep2_rows, key=lambda r: r["mean_sla"])
    ep1_rows = [r for r in table if r["ep"] == "Ep1"]
    stmt = ("Ep2 (v35_val_N6_faulty/ep001, Cond A) mean SLA_v3 at mu_rb=0: "
            + ", ".join(f"sigma={r['sigma_label']}->{r['mean_sla']:.2f}" for r in ep2_rows)
            + f". Max Ep2 mean SLA {max_ep2['mean_sla']:.2f} at sigma={max_ep2['sigma_label']} "
            + f"({240.0 - max_ep2['mean_sla']:.2f} pts below the 240-255 plateau). "
            + f"Criterion mean SLA in [240,255]: high-sigma {list(high_labels)} -> "
            + str(reached) + f" (verdict {verdict}).")
    p1["ep2_plateau"] = {
        "criterion": "mean SLA_v3 over 16 seeds in [240, 255] at mu_rb=0",
        "high_sigma_set": list(high_labels),
        "by_sigma": {r["sigma_label"]: {"mean_sla": r["mean_sla"], "std_sla": r["std_sla"],
                                        "in_240_255": r["in_240_255"]} for r in ep2_rows},
        "high_sigma_in_plateau": reached,
        "high_sigma_plateau_reached": bool(all(reached.values())),
        "max_mean_sla": {"sigma_label": max_ep2["sigma_label"], "sigma": max_ep2["sigma"],
                         "mean_sla": max_ep2["mean_sla"],
                         "gap_below_240_pts": float(240.0 - max_ep2["mean_sla"])},
        "verdict": verdict,
        "statement": stmt,
    }
    report["part1_sigma_sweep"] = p1
    report["invariants"] = {"reset_parity": parity, "part1": checks_p1}
    save_report(report, out_path)
    print(f"[P1] done wall={p1['wall_s']}s rss={rss_mb():.0f}MB peak={peak_rss_mb():.0f}MB "
          f"verdict={verdict}", flush=True)

    # 4) Part 2: gradients (a),(b),(c) + entropy from helper
    grad_sigmas = [(lab, actual_sigma if sig is None else sig) for lab, sig in GRAD_SIGMAS]
    t_p2 = time.time()
    cells, rows, checks_p2 = run_gradients(env, epdatas, grad_sigmas, gamma_train)

    # sign hypothesis check (dispatch: Ep1 positive = increasing mu good; Ep2 negative = push mu down)
    prim = "c_stepwise_gamma1_centered"
    est_list = ("a_true_return_centered", "b_stepwise_discounted_centered",
                "c_stepwise_gamma1_centered")
    by_est = {}
    for est in est_list:
        d = {}
        for r in rows:
            if r["estimator"] == est:
                se = float(r["se_total"])
                d[f"{r['ep']}|{r['sigma_label']}"] = {
                    "value_total_dJ_dmu": r["value_total_dJ_dmu"],
                    "value_per_macro_step": r["value_per_macro_step"],
                    "se_total": se,
                    "se_per_macro_step": r["se_per_macro_step"],
                    "z_score_total": float(r["value_total_dJ_dmu"] / se) if se > 0 else None,
                    "sign": r["sign"],
                    "ascent_direction": r["ascent_direction"],
                }
        by_est[est] = d

    def _sg(est, ep_id, sig_label):
        v = by_est[est].get(f"{ep_id}|{sig_label}")
        return None if v is None else float(v["value_total_dJ_dmu"])

    ep2_expected = {est: {sl: bool(_sg(est, "Ep2", sl) < 0) for sl in ("actual_init", "0.10")}
                    for est in est_list}
    ep1_expected = {est: {sl: bool(_sg(est, "Ep1", sl) > 0) for sl in ("actual_init", "0.10")}
                    for est in est_list}
    sign_check = {
        "convention": ("grad = dJ/dmu, J = E[-SLA_v3]; value > 0 => gradient ascent increases mu_rb "
                       "(dispatch: good direction for Ep1); Ep2 expected < 0 => pushes mu down"),
        "primary_estimator": prim,
        "Ep2_negative_expected": ep2_expected,
        "Ep1_positive_expected": ep1_expected,
        "Ep2_hypothesis_confirmed_all_sigma_primary": bool(all(ep2_expected[prim].values())),
        "Ep2_hypothesis_confirmed_all_sigma_all_estimators": bool(
            all(all(v.values()) for v in ep2_expected.values())),
        "Ep1_hypothesis_confirmed_all_sigma_primary": bool(all(ep1_expected[prim].values())),
        "Ep1_positive_only_for_a_estimator_at_actual_sigma": bool(
            (_sg("a_true_return_centered", "Ep1", "actual_init") or 0.0) > 0
            and (_sg(prim, "Ep1", "actual_init") or 0.0) < 0),
        "by_estimator": by_est,
    }
    p2 = {
        "n_seeds_per_cell": N_SEEDS_GRAD,
        "n_macro_steps": NSTEPS,
        "gamma_train": gamma_train,
        "sigma_values": [{"label": lab, "sigma": float(sig)} for lab, sig in grad_sigmas],
        "estimator_definitions": {
            "a_true_return_centered": "mean_s[(-SLA_s - baseline)*sum_t score_t], baseline=mean_s(-SLA_s), R_s=sum_t r_t=-SLA_s",
            "a_true_return_uncentered": "mean_s[-SLA_s * sum_t score_t]",
            "b_stepwise_discounted_centered": "mean_{s,t}[(G_t^gamma - baseline_t)*score_t], G_t=sum_{k>=t} gamma^{k-t} r_k, baseline_t=mean_s G_t, gamma=T.GAMMA (lambda=1 MC)",
            "b_stepwise_discounted_uncentered": "mean_{s,t}[G_t^gamma * score_t] (no per-step baseline)",
            "c_stepwise_gamma1_centered": "same as b with gamma=1.0",
            "c_stepwise_gamma1_uncentered": "same as b uncentered with gamma=1.0",
            "reward_definition": "r_t = -(SLA_t - SLA_{t-1}), SLA_{-1}=0 (VecEdgeEnv._macro_outputs); sum_t r_t = -SLA_T",
        },
        "score_definition": {
            "expression": "d/dmu log p_tobit(z | m=rb_base+mu, sigma) at mu=0",
            "lower_atom_z<=0": "-phi(m/sigma)/(sigma*Phi(-m/sigma)), m=rb_base",
            "interior_0<z<0.45": "(z-m)/sigma^2",
            "upper_atom_z>=0.45": "+phi((m-0.45)/sigma)/(sigma*Phi((m-0.45)/sigma))",
            "sign_convention": "grad = dJ/dmu, J=E[-SLA_v3]; positive => increasing mu_rb improves objective (ascent direction); gradient descent updates mu <- mu - lr*dL/dmu",
            "normalization_note": "value_total_dJ_dmu = whole-episode gradient estimate; value_per_macro_step = value_total/1310; value_per_131_literal = value_total/131 (dispatch wrote '/131', likely /1310 typo; both reported). For (b)/(c), value_literal is the literal mean over seeds and steps (= per-macro-step) and value_total = value_literal*1310.",
        },
        "per_cell_summary": cells,
        "table": rows,
        "sign_hypothesis_check": sign_check,
        "checks": checks_p2,
        "wall_s": round(time.time() - t_p2, 1),
    }
    report["part2_gradients"] = p2
    report["invariants"]["part2"] = checks_p2
    report["ranked_causal_hypotheses"] = build_ranking(report)

    # dispatch-named aliases + headline
    report["sigma_landscape"] = table
    report["gradients_table"] = rows
    rep_ent = report["entropy_term"]["by_sigma"]
    report["headline"] = {
        "actual_init_sigma": actual_sigma,
        "actual_init_sigma_source": "exp(log_std_rb init) from v2/train/train_recurrent_ppo.py PPONet default "
                                    "log_std_rb=-1.2 (see trainer_header.citations)",
        "ep2_high_sigma_plateau_240_255_reached": bool(all(reached.values())),
        "ep2_plateau_verdict": verdict,
        "ep2_high_sigma_mean_sla": {k: v["mean_sla"] for k, v in high.items()},
        "ep2_mean_sla_at_mu0_by_sigma": {r["sigma_label"]: r["mean_sla"] for r in ep2_rows},
        "ep1_mean_sla_at_mu0_by_sigma": {r["sigma_label"]: r["mean_sla"] for r in ep1_rows},
        "gradient_signs_primary_stepwise_gamma1_centered": {
            f"{r['ep']}|{r['sigma_label']}": {
                "total_dJ_dmu": r["value_total_dJ_dmu"], "per_macro_step": r["value_per_macro_step"],
                "se_per_macro_step": r["se_per_macro_step"], "sign": r["sign"],
                "ascent_direction": r["ascent_direction"]}
            for r in rows if r["estimator"] == prim},
        "gradient_signs_episode_return_centered": {
            f"{r['ep']}|{r['sigma_label']}": {
                "total_dJ_dmu": r["value_total_dJ_dmu"], "per_macro_step": r["value_per_macro_step"],
                "se_per_macro_step": r["se_per_macro_step"], "sign": r["sign"],
                "ascent_direction": r["ascent_direction"]}
            for r in rows if r["estimator"] == "a_true_return_centered"},
        "entropy_drift_by_sigma": {
            lab: {"dH_dmu_m0_rb_base0": rep_ent[lab]["dH_dmu_m0_rb_base0"],
                  "ascent_grad_ent_init": rep_ent[lab]["by_ent_coef"]["ent_coef_init"]["ascent_grad_contribution_dJ_dmu_per_step"],
                  "ascent_grad_ent_end": rep_ent[lab]["by_ent_coef"]["ent_coef_end"]["ascent_grad_contribution_dJ_dmu_per_step"],
                  "direction": rep_ent[lab]["by_ent_coef"]["ent_coef_init"]["ascent_direction"]}
            for lab in ("actual_init", "0.10")},
        "top_mu_drift_mechanisms": [
            {"rank": h["rank"], "hypothesis": h["hypothesis"],
             "value_per_macro_step_dJ_dmu": h["value_per_macro_step_dJ_dmu"],
             "ascent_direction": h["ascent_direction"]}
            for h in report["ranked_causal_hypotheses"]["per_step_mu_drift_dJ_dmu"][:6]],
        "top_sigma_sla_effects": [
            {"rank": h["rank"], "hypothesis": h["hypothesis"], "mean_rb": h["mean_rb"],
             "delta_sla_pts_vs_sigma003": h["delta_sla_pts_vs_sigma003"]}
            for h in report["ranked_causal_hypotheses"]["sigma_sla_effect_points"][:6]],
    }
    save_report(report, out_path)
    print(f"[P2] done wall={p2['wall_s']}s rss={rss_mb():.0f}MB peak={peak_rss_mb():.0f}MB", flush=True)

    # 5) invariants summary + runtime + final save
    inv = report["invariants"]
    inv["hard_checks"] = {
        "forbidden_guard_passed": True,
        "val_only_paths": [ep["path"] for ep in report["config"]["episodes"]],
        "no_training_updates": True,
        "entropy_autograd_vs_finite_diff_max_err": max(
            abs(v["dH_dmu_m0_rb_base0"] - v["finite_diff_dH_dm"])
            for k, v in report["entropy_term"]["by_sigma"].items()),
        "score_formula_vs_autograd_max_abs_err": report["score_formula_verification"]["max_abs_err"],
        "score_formula_pass_lt_1e-8": report["score_formula_verification"]["pass_lt_1e-8"],
        "part1_all_nst_eq_1310": bool(checks_p1.get("all_nst_eq_1310")),
        "part1_rb_base_zero_observed": bool(checks_p1.get("rb_base_zero")),
        "part1_conservation_err_max": checks_p1.get("conservation_err_max"),
        "part2_all_nst_eq_1310": bool(checks_p2.get("all_nst_eq_1310")),
        "part2_rb_base_zero_observed": bool(checks_p2.get("rb_base_zero")),
        "part2_telescoping_err_max": checks_p2.get("telescoping_err_max"),
        "part2_sla_trace_last_vs_metrics_err_max": checks_p2.get("sla_trace_last_vs_metrics_err_max"),
        "part2_score_abs_mean_max_over_se": checks_p2.get("score_abs_mean_max_over_se"),
        "part2_G0_vs_return_err_max": checks_p2.get("G0_vs_return_err_max"),
        "analytic_mean_rb_max_abs_err": float(max(r["mean_rb_abs_err"] for r in table)),
        "analytic_p0_max_abs_err": float(max(r["frac_rb_zero_abs_err"] for r in table)),
        "all_finite": bool(checks_p1.get("all_finite") and checks_p2.get("all_finite")),
    }
    inv["assertions"] = {
        "mean_rb_analytic_tol": 0.01,
        "mean_rb_within_tol": bool(max(r["mean_rb_abs_err"] for r in table) < 0.01),
        "p0_analytic_tol": 0.017,
        "p0_within_tol": bool(max(r["frac_rb_zero_abs_err"] for r in table) < 0.017),
        "telescoping_tol": 1e-8,
        "telescoping_ok": bool(checks_p2.get("telescoping_err_max", 1.0) < 1e-8),
        "sla_trace_vs_metrics_tol": 1e-9,
        "sla_trace_vs_metrics_ok": bool(checks_p2.get("sla_trace_last_vs_metrics_err_max", 1.0) < 1e-9),
        "score_mean_zero_tol_z": 6.0,
        "score_mean_zero_ok": bool(checks_p2.get("score_abs_mean_max_over_se", 99) < 6.0),
    }
    rss_mb()  # refresh process peak before reporting
    report["runtime"] = {
        "wall_time_s": round(time.time() - t_start, 2),
        "rss_peak_main_mb": round(peak_rss_mb(), 1),
        "rss_peak_torch_helper_mb": float(helper["helper_rss_peak_mb"]),
        "rss_peak_process_max_mb": round(max(peak_rss_mb(), float(helper["helper_rss_peak_mb"])), 1),
        "rss_note": ("Main rollout process and torch helper are separate processes; main never imports "
                     "torch. Budget RSS<300MB applies to the rollout process; the isolated torch helper "
                     "is reported separately (~430-520MB is torch 2.6.0+cu126 import alone)."),
    }
    report["status"] = "COMPLETE"
    report["exit_code"] = 0
    report.pop("_out_path", None)
    save_report(report, out_path)

    # stdout summary
    print("\n=== SIGMA SWEEP (mu_rb=0; 16 seeds/cell) ===", flush=True)
    hdr = f"{'ep':4} {'sigma':>12} {'mean_rb':>8} {'P(rb=0)':>8} {'SLA_mean':>9} {'SLA_std':>8} {'fresh':>8} {'undel':>7} {'in240-255':>9}"
    print(hdr, flush=True)
    for r in table:
        print(f"{r['ep']:4} {r['sigma_label']:>12} {r['mean_rb']:8.4f} {r['frac_rb_zero']:8.4f} "
              f"{r['mean_sla']:9.2f} {r['std_sla']:8.2f} {r['mean_fresh']:8.2f} {r['mean_undel']:7.2f} "
              f"{str(r['in_240_255']):>9}", flush=True)
    print(f"\nEp2 plateau verdict: {verdict} ({reached})", flush=True)
    print("\n=== GRADIENTS (dJ/dmu, J=E[-SLA]; 32 seeds/cell) ===", flush=True)
    print(f"{'ep':4} {'sigma':>12} {'estimator':<34} {'total':>10} {'per_step':>10} {'se_step':>9} {'sign':>4} {'dir':<12}", flush=True)
    for r in rows:
        print(f"{r['ep']:4} {r['sigma_label']:>12} {r['estimator']:<34} {r['value_total_dJ_dmu']:10.4f} "
              f"{r['value_per_macro_step']:10.5f} {r['se_per_macro_step']:9.5f} {r['sign']:>4} "
              f"{r['ascent_direction']:<12}", flush=True)
    print("\n=== ENTROPY TERM (dH/dmu at mu=0, rb_base=0; trainer loss has -ent_coef*H) ===", flush=True)
    for lab in ("actual_init", "0.10"):
        e = report["entropy_term"]["by_sigma"][lab]
        for cl in ("ent_coef_init", "ent_coef_end"):
            c = e["by_ent_coef"][cl]
            print(f"sigma={lab:>11} dH/dmu={e['dH_dmu_m0_rb_base0']:+.5f} {cl}={c['ent_coef']} "
                  f"ascent_grad={c['ascent_grad_contribution_dJ_dmu_per_step']:+.3e} "
                  f"delta_mu@LR0={c['delta_mu_at_LR0_per_step_raw_gradient']:+.3e} "
                  f"dir={c['ascent_direction']}", flush=True)
    print("\n=== RANKED CAUSAL HYPOTHESES (per-step mu drift) ===", flush=True)
    for h in report["ranked_causal_hypotheses"]["per_step_mu_drift_dJ_dmu"][:12]:
        print(f"{h['rank']:2}. {h['hypothesis']:<62} per_step={h['value_per_macro_step_dJ_dmu']:+.5g} "
              f"sign={h['sign']} dir={h['ascent_direction']}", flush=True)
    print("\n=== TOP SIGMA SLA EFFECTS ===", flush=True)
    for h in report["ranked_causal_hypotheses"]["sigma_sla_effect_points"][:6]:
        print(f"{h['rank']:2}. {h['hypothesis']:<46} mean_rb={h['mean_rb']:.4f} "
              f"dSLA={h['delta_sla_pts_vs_sigma003']:+.2f} pts", flush=True)
    rt = report["runtime"]
    print("\n" + json.dumps({"status": report["status"], "exit_code": 0,
                             "wall_time_s": rt["wall_time_s"],
                             "rss_peak_main_mb": rt["rss_peak_main_mb"],
                             "rss_peak_torch_helper_mb": rt["rss_peak_torch_helper_mb"],
                             "report": str(out_path)}, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--torch-helper", action="store_true",
                    help="internal: run the torch-only helper (trainer sigma/entropy/score check)")
    args = ap.parse_args()
    if args.torch_helper:
        res = torch_helper()
        print("<<<TORCH_HELPER_JSON>>>")
        print(json.dumps(_to_py(res), allow_nan=False))
        print("<<<END_TORCH_HELPER_JSON>>>")
        return
    run_main(args)


if __name__ == "__main__":
    main()
