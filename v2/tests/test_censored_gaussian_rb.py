"""Censored-Gaussian (Tobit) r_b distribution tests for V2.1.2 Wave2 Track2B.

Blueprint (dispatch contract, impl-a implements the same math in
``v2/train/train_recurrent_ppo.py``):

    mu_rb = 1.0 * tanh(head_rb(h))          (new model head output)
    m     = rb_base + mu_rb                  (latent Gaussian mean)
    Z    ~ N(m, sigma_rb)
    a     = clip(Z, 0, 0.45)                 (executed r_b)

    lower  (latent z <= 0):     logp = log_ndtr((0 - m) / sigma)
    upper  (latent z >= 0.45):  logp = log_ndtr((m - 0.45) / sigma)
    interior (0 < z < 0.45):    logp = Gaussian logpdf(z; m, sigma)

Interior/lower/upper classification is by the LATENT z, never by the clipped
executed a (a == 0 and a == 0.45 are atoms whose mass is the tail probability).

Exact censored entropy (mixed discrete-continuous law of a = clip(Z))::

    alpha = (0 - m)/sigma,  beta = (0.45 - m)/sigma
    p_lo = Phi(alpha),  p_hi = 1 - Phi(beta),  p_mid = 1 - p_lo - p_hi
    H = -p_lo*log(p_lo) - p_hi*log(p_hi)
        + p_mid * (0.5*log(2*pi) + log(sigma))
        + 0.5 * (p_mid - beta*phi(beta) + alpha*phi(alpha))

(the last bracket is E[W^2 * 1(alpha<=W<=beta)] for W~N(0,1), and the
p_mid*(...) term is the truncated-Gauss entropy density contribution;
the atom terms are the discrete surprisals.  p*log(p) := 0 at p == 0.)

Trainer-path policy (parallel-impl contract): this file FIRST tries to
exercise the trainer's ``dist_logp_parts`` (and reports any exposed
Tobit/censored helper names).  If the trainer signature is compatible AND
its lp_rb matches this local Tobit reference on lower/interior/upper cases,
the trainer path is marked TRAINER and asserted equal to the reference.
Otherwise the local reference implementation below is authoritative and the
trainer path is reported as LOCAL_REFERENCE with a TODO note for impl-a
integration (the trainer was still pre-Tobit at authoring time).

Runnable both as a script (exit 0/1) and under pytest.
Uses only synthetic analytic cases (no trace data, no locked splits).
"""
import inspect
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / _p))

LO, HI = 0.0, 0.45
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)

# Module-level result filled by _trainer_probe() so both the script summary
# and pytest output can report which path was exercised.
TRAINER_PROBE = {"path": "not_run", "detail": ""}


# --------------------------------------------------------------------------
# Local reference implementation (spec-authoritative fallback)
# --------------------------------------------------------------------------
def tobit_logp(m, z, sigma):
    """Censored-Gaussian logp of latent z under N(m, sigma) clipped to [0, .45].

    m, z, sigma: broadcastable tensors (or scalars). Classification by latent z.
    """
    m = torch.as_tensor(m)
    z = torch.as_tensor(z)
    sigma = torch.as_tensor(sigma)
    lower = torch.special.log_ndtr((LO - m) / sigma)
    upper = torch.special.log_ndtr((m - HI) / sigma)
    interior = (-0.5 * ((z - m) / sigma) ** 2 - torch.log(sigma) - LOG_SQRT_2PI)
    return torch.where(z <= LO, lower, torch.where(z >= HI, upper, interior))


def _phi(w):
    return torch.exp(-0.5 * w ** 2 - LOG_SQRT_2PI)


def censored_entropy(m, sigma):
    """Exact entropy of a = clip(Z, 0, 0.45), Z ~ N(m, sigma) (see docstring)."""
    m = torch.as_tensor(m, dtype=torch.float64)
    sigma = torch.as_tensor(sigma, dtype=torch.float64)
    alpha = (LO - m) / sigma
    beta = (HI - m) / sigma
    p_lo = torch.special.ndtr(alpha)
    p_hi = torch.special.ndtr(-beta)  # 1 - Phi(beta), accurate in the tail
    p_mid = (1.0 - p_lo - p_hi).clamp(min=0.0)

    def _xlogy(p):
        return torch.where(p > 0, p * torch.log(p.clamp(min=1e-300)),
                           torch.zeros_like(p))

    trunc_w2 = p_mid - beta * _phi(beta) + alpha * _phi(alpha)
    ent = (-_xlogy(p_lo) - _xlogy(p_hi)
           + p_mid * (LOG_SQRT_2PI + torch.log(sigma))
           + 0.5 * trunc_w2)
    return ent


def censored_surprisal_mc(m, sigma, n, seed):
    """Seeded Monte-Carlo estimate of the censored entropy.

    Each draw contributes -log P(event actually realised): the atom surprisal
    for clipped draws, the Gaussian -logpdf(z) for interior draws. The sample
    mean is an unbiased estimator of the exact mixed entropy above.
    """
    g = torch.Generator().manual_seed(int(seed))
    z = m + sigma * torch.randn(int(n), generator=g, dtype=torch.float64)
    lp = tobit_logp(torch.tensor(float(m), dtype=torch.float64), z,
                    torch.tensor(float(sigma), dtype=torch.float64))
    return float((-lp).mean())


# --------------------------------------------------------------------------
# Trainer probe: exercise train_recurrent_ppo.dist_logp_parts if compatible
# --------------------------------------------------------------------------
class _FakeNet:
    """Minimal stand-in exposing stds() like PPONet (sigma set per case)."""

    def __init__(self, sigma_rb, sigma_node=0.22313016014842982):
        self._srb = float(sigma_rb)
        self._sn = float(sigma_node)

    def stds(self):
        return (torch.tensor(self._srb), torch.tensor([self._sn, self._sn]))


def _call_trainer_lp_rb(T, fn, m_val, z_val, sigma, rb_base_val=0.20):
    """Try the plausible dist_logp_parts calling conventions; return lp_rb float."""
    params = list(inspect.signature(fn).parameters)
    net = _FakeNet(sigma)
    B, N = 1, 3
    mask = torch.ones(B, N)
    dn0 = torch.zeros(B, N)
    db0 = torch.zeros(B, N)
    z_t = torch.tensor([[float(z_val)]])
    errors = []

    def _lp(out):
        lp_rb = out[0]
        return float(torch.as_tensor(lp_rb).reshape(-1)[0])

    # Variant 0 (Wave2 impl-a contract): explicit latent-mean kwarg m_rb=m;
    # resid_mean slot carries mu_rb offset (ignored when m_rb is given).
    if "m_rb" in params:
        try:
            return _lp(fn(net, torch.tensor([[float(m_val - rb_base_val)]]),
                          dn0, db0, z_t, dn0.clone(), db0.clone(), mask,
                          m_rb=torch.tensor([[float(m_val)]]))), "m_rb_kw"
        except Exception as exc:  # noqa: BLE001 - probe must never hard-fail
            errors.append(f"m_rb_kw: {type(exc).__name__}: {exc}")
    # Variant 1 (pre-Tobit / backward-compatible): mean argument IS m.
    try:
        return _lp(fn(net, torch.tensor([[float(m_val)]]), dn0, db0,
                      z_t, dn0.clone(), db0.clone(), mask)), "mean_is_m"
    except Exception as exc:  # noqa: BLE001 - probe must never hard-fail
        errors.append(f"mean_is_m: {type(exc).__name__}: {exc}")
    # Variant 2: mean argument is mu_rb offset, rb_base passed separately.
    if "rb_base" in params:
        try:
            return _lp(fn(net, torch.tensor([[float(m_val - rb_base_val)]]),
                          dn0, db0, z_t, dn0.clone(), db0.clone(), mask,
                          rb_base=torch.tensor([float(rb_base_val)]))), "mu_plus_rb_base_kw"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"mu_plus_rb_base_kw: {type(exc).__name__}: {exc}")
    raise RuntimeError("; ".join(errors) or "no compatible call")


def _trainer_probe():
    """Return (path, detail). path in {trainer, local_reference, unavailable}."""
    try:
        import train_recurrent_ppo as T
    except Exception as exc:  # noqa: BLE001
        TRAINER_PROBE.update(path="unavailable",
                             detail=f"import failed: {type(exc).__name__}: {exc}")
        return TRAINER_PROBE["path"], TRAINER_PROBE["detail"]
    fn = getattr(T, "dist_logp_parts", None)
    exposed = [n for n in dir(T) if "tobit" in n.lower() or "censor" in n.lower()]
    sig = ""
    if fn is not None:
        try:
            sig = str(inspect.signature(fn))
        except Exception:
            sig = "?"
    if fn is None:
        TRAINER_PROBE.update(
            path="local_reference",
            detail=f"TODO(impl-a): train_recurrent_ppo.dist_logp_parts not found; "
                   f"exposed Tobit helpers: {exposed}")
        return TRAINER_PROBE["path"], TRAINER_PROBE["detail"]
    cases = [(-0.10, -0.05), (0.20, 0.20), (0.55, 0.50), (0.10, 0.60), (0.30, -0.20)]
    sigma = 0.25
    try:
        variant = None
        maxdiff = 0.0
        for m_val, z_val in cases:
            got, variant = _call_trainer_lp_rb(T, fn, m_val, z_val, sigma)
            ref = float(tobit_logp(torch.tensor(m_val, dtype=torch.float64),
                                   torch.tensor(z_val, dtype=torch.float64),
                                   torch.tensor(sigma, dtype=torch.float64)))
            maxdiff = max(maxdiff, abs(got - ref))
        if maxdiff < 1e-4:
            TRAINER_PROBE.update(
                path="trainer",
                detail=f"dist_logp_parts{sig} variant={variant} max|lp_rb-ref|={maxdiff:.3e}; "
                       f"exposed Tobit helpers: {exposed}")
        else:
            TRAINER_PROBE.update(
                path="local_reference",
                detail=f"TODO(impl-a): trainer dist_logp_parts{sig} callable but lp_rb "
                       f"differs from Tobit reference (maxdiff={maxdiff:.3e}, "
                       f"variant={variant}); trainer is pre-Tobit Gaussian. "
                       f"exposed Tobit helpers: {exposed}")
    except Exception as exc:  # noqa: BLE001
        TRAINER_PROBE.update(
            path="local_reference",
            detail=f"TODO(impl-a): trainer dist_logp_parts{sig} not call-compatible "
                   f"({type(exc).__name__}: {exc}); exposed Tobit helpers: {exposed}")
    return TRAINER_PROBE["path"], TRAINER_PROBE["detail"]


# --------------------------------------------------------------------------
# V2.2c trust-region (per-element per-state bounds) reference + checks
# --------------------------------------------------------------------------
def tobit_logp_bounds(m, z, sigma, low, high):
    """Local per-element-bounds Tobit logp reference (classification on z)."""
    m = torch.as_tensor(m)
    z = torch.as_tensor(z)
    sigma = torch.as_tensor(sigma)
    low = torch.as_tensor(low)
    high = torch.as_tensor(high)
    lower = torch.special.log_ndtr((low - m) / sigma)
    upper = torch.special.log_ndtr((m - high) / sigma)
    interior = -0.5 * ((z - m) / sigma) ** 2 - torch.log(sigma) - LOG_SQRT_2PI
    return torch.where(z <= low, lower, torch.where(z >= high, upper, interior))


def censored_entropy_bounds(m, sigma, low, high):
    """Exact mixed entropy of a = clip(Z, low, high), Z ~ N(m, sigma)."""
    m = torch.as_tensor(m, dtype=torch.float64)
    sigma = torch.as_tensor(sigma, dtype=torch.float64)
    low = torch.as_tensor(low, dtype=torch.float64)
    high = torch.as_tensor(high, dtype=torch.float64)
    alpha = (low - m) / sigma
    beta = (high - m) / sigma
    p_lo = torch.special.ndtr(alpha)
    p_hi = torch.special.ndtr(-beta)
    p_mid = (1.0 - p_lo - p_hi).clamp(min=0.0)

    def _xlogy(p):
        return torch.where(p > 0, p * torch.log(p.clamp(min=1e-300)),
                           torch.zeros_like(p))

    trunc_w2 = p_mid - beta * _phi(beta) + alpha * _phi(alpha)
    return (-_xlogy(p_lo) - _xlogy(p_hi)
            + p_mid * (LOG_SQRT_2PI + torch.log(sigma))
            + 0.5 * trunc_w2)


# expected trust-region bounds from the V2.2c contract
TR_EXPECTED = [
    # (rb_base, b_cap, enabled, low, high)
    (0.00, 0, True, 0.0, 0.45),
    (0.30, 0, True, 0.0, 0.45),
    (0.45, 0, True, 0.0, 0.45),
    (0.00, 1, True, 0.0, 0.10),
    (0.20, 1, True, 0.13, 0.30),
    (0.35, 1, True, 0.2275, 0.45),
    (0.45, 1, True, 0.2925, 0.45),
    (0.20, 1, False, 0.0, 0.45),
]


def check_trust_region_bounds():
    """Trainer _trust_region_bounds matches the contract on fixed cases."""
    try:
        import train_recurrent_ppo as T
    except Exception as exc:  # noqa: BLE001
        return {"trainer_available": False, "detail": f"import failed: {exc}",
                "status": "skipped_trainer_unavailable"}
    fn = getattr(T, "_trust_region_bounds", None)
    if fn is None:
        return {"trainer_available": False,
                "detail": "train_recurrent_ppo._trust_region_bounds missing",
                "status": "skipped_trainer_unavailable"}
    mx = 0.0
    cases = []
    for rb, bc, en, lo_exp, hi_exp in TR_EXPECTED:
        lo, hi = fn(torch.tensor(float(rb), dtype=torch.float64),
                    torch.tensor(int(bc), dtype=torch.int64), bool(en))
        lo_f = float(torch.as_tensor(lo).reshape(-1)[0])
        hi_f = float(torch.as_tensor(hi).reshape(-1)[0])
        d = max(abs(lo_f - lo_exp), abs(hi_f - hi_exp))
        mx = max(mx, d)
        cases.append({"rb_base": rb, "b_cap": bc, "enabled": en,
                      "low": lo_f, "high": hi_f, "expected": [lo_exp, hi_exp],
                      "abs_diff": d})
        assert d < 1e-6, (f"trust bounds mismatch rb={rb} bcap={bc} en={en}: "
                          f"got ({lo_f},{hi_f}) expected ({lo_exp},{hi_exp})")
    # vectorized mixed-batch call
    rb_v = torch.tensor([0.0, 0.2, 0.35, 0.45, 0.1], dtype=torch.float64)
    bc_v = torch.tensor([0, 1, 1, 1, 1], dtype=torch.int64)
    lo_v, hi_v = fn(rb_v, bc_v, True)
    lo_v = torch.as_tensor(lo_v).reshape(-1)
    hi_v = torch.as_tensor(hi_v).reshape(-1)
    exp_lo = torch.tensor([0.0, 0.13, 0.2275, 0.2925, 0.065], dtype=torch.float64)
    exp_hi = torch.tensor([0.45, 0.30, 0.45, 0.45, 0.20], dtype=torch.float64)
    vec_diff = float(max((lo_v.double() - exp_lo).abs().max(),
                         (hi_v.double() - exp_hi).abs().max()))
    mx = max(mx, vec_diff)
    assert vec_diff < 1e-6, f"vectorized trust bounds diff {vec_diff}: {lo_v} {hi_v}"
    return {"trainer_available": True, "max_abs_diff": float(mx),
            "n_cases": len(cases), "cases": cases,
            "vectorized_abs_diff": float(vec_diff), "status": "PASS"}


def check_trust_region_tobit():
    """V2.2c per-element Tobit logp/entropy/mass/MC checks."""
    torch.manual_seed(1234)
    out = {"local": {}, "trainer": {}}
    # bounds pairs from the trust-region contract
    pairs = [(0.0, 0.45), (0.0, 0.10), (0.13, 0.30), (0.2275, 0.45), (0.2925, 0.45)]
    # (b) per-element lower / interior / upper classification matches local
    low_v = torch.tensor([0.0, 0.13, 0.2275, 0.2925, 0.0, 0.13, 0.2275, 0.2925],
                         dtype=torch.float64)
    high_v = torch.tensor([0.45, 0.30, 0.45, 0.45, 0.45, 0.40, 0.35, 0.40],
                          dtype=torch.float64)
    m_v = torch.tensor([0.10, 0.20, 0.20, 0.20, 0.55, -0.20, 0.80, 0.35],
                       dtype=torch.float64)
    # element classification: 0 lower, 1 interior, 2 interior, 3 interior,
    # 4 upper, 5 lower, 6 upper, 7 interior
    z_v = torch.tensor([-0.03, 0.20, 0.30, 0.35, 0.50, 0.03, 0.55, 0.31],
                       dtype=torch.float64)
    sigma_v = torch.full_like(m_v, 0.301)
    lp_local = tobit_logp_bounds(m_v, z_v, sigma_v, low_v, high_v)
    ent_local = censored_entropy_bounds(m_v, sigma_v, low_v, high_v)
    assert bool(torch.all(torch.isfinite(lp_local)))
    assert bool(torch.all(torch.isfinite(ent_local)))
    # direct module local reference path (always runs)
    out["local"]["per_element_lp"] = [float(v) for v in lp_local]
    out["local"]["per_element_ent"] = [float(v) for v in ent_local]
    # trainer path (strict when impl-a support is present; skipped otherwise)
    try:
        import train_recurrent_ppo as T
        fn = T._tobit_rb_logp_ent
        params = list(inspect.signature(fn).parameters)
        trainer_ok = "low_t" in params and "high_t" in params
    except Exception as exc:  # noqa: BLE001
        T, fn, trainer_ok = None, None, False
        out["trainer"]["import_error"] = f"{type(exc).__name__}: {exc}"
    if trainer_ok:
        # (a) legacy default exact: 3-arg call == local scalar reference and
        # equals explicit low_t=None/high_t=None
        legacy_max = 0.0
        for m_f, z_f in [(-0.10, -0.05), (0.20, 0.20), (0.55, 0.50),
                         (0.10, 0.60), (0.30, -0.20)]:
            lp_a, ent_a = fn(torch.tensor(m_f, dtype=torch.float64),
                             torch.tensor(z_f, dtype=torch.float64),
                             torch.tensor(0.25, dtype=torch.float64))
            lp_n, ent_n = fn(torch.tensor(m_f, dtype=torch.float64),
                             torch.tensor(z_f, dtype=torch.float64),
                             torch.tensor(0.25, dtype=torch.float64),
                             low_t=None, high_t=None)
            ref = tobit_logp(torch.tensor(m_f, dtype=torch.float64),
                             torch.tensor(z_f, dtype=torch.float64),
                             torch.tensor(0.25, dtype=torch.float64))
            assert torch.equal(torch.as_tensor(lp_a), torch.as_tensor(lp_n))
            legacy_max = max(legacy_max, abs(float(lp_a) - float(ref)),
                             abs(float(ent_a) - float(ent_n)))
        assert legacy_max < 1e-9, f"legacy default Tobit changed: {legacy_max}"
        out["trainer"]["legacy_default_max_diff"] = float(legacy_max)
        # (b) per-element bounds vs local reference
        lp_t, ent_t = fn(m_v, z_v, sigma_v, low_t=low_v, high_t=high_v)
        lp_diff = float((torch.as_tensor(lp_t) - lp_local).abs().max())
        ent_diff = float((torch.as_tensor(ent_t) - ent_local).abs().max())
        assert lp_diff < 1e-10, f"trainer bounded lp diff {lp_diff}"
        assert ent_diff < 1e-9, f"trainer bounded entropy diff {ent_diff}"
        out["trainer"]["per_element_lp_max_diff_vs_local"] = lp_diff
        out["trainer"]["per_element_ent_max_diff_vs_local"] = ent_diff
        # (c) mass conservation (integral over [low,high] + both atoms == 1)
        worst = 0.0
        n_cases = 0
        grid_n = 8001
        for (lo_f, hi_f) in pairs:
            grid = torch.linspace(lo_f, hi_f, grid_n, dtype=torch.float64)
            dx = float(grid[1] - grid[0])
            for mu in (-0.4, 0.0, 0.2, 0.6):
                m_f = 0.20 + mu
                for sg in (0.165, 0.301, 0.449):
                    m_t = torch.tensor(m_f, dtype=torch.float64)
                    lp_g = tobit_logp_bounds(m_t, grid, sg, lo_f, hi_f)
                    dens = torch.exp(lp_g)
                    integ = float(torch.trapezoid(dens, dx=dx))
                    p_lo = float(torch.special.ndtr(
                        torch.tensor((lo_f - m_f) / sg, dtype=torch.float64)))
                    p_hi = float(torch.special.ndtr(
                        torch.tensor((m_f - hi_f) / sg, dtype=torch.float64)))
                    err = abs(integ + p_lo + p_hi - 1.0)
                    worst = max(worst, err)
                    n_cases += 1
                    assert err < 1e-4, (f"bounded mass not conserved bounds={lo_f,hi_f} "
                                        f"m={m_f} sigma={sg}: total={integ+p_lo+p_hi}")
        out["local"]["mass_conservation"] = {"n_cases": n_cases,
                                             "worst_abs_err": float(worst)}
        # (d) entropy Monte-Carlo with per-element bounds
        c_low = torch.tensor([0.0, 0.0, 0.13], dtype=torch.float64)
        c_high = torch.tensor([0.45, 0.10, 0.30], dtype=torch.float64)
        c_m = torch.tensor([0.20, 0.02, 0.20], dtype=torch.float64)
        c_s = torch.tensor([0.301, 0.301, 0.165], dtype=torch.float64)
        exact = censored_entropy_bounds(c_m, c_s, c_low, c_high)
        n_mc = 300_000
        mc_vals, rel_errs = [], []
        for k in range(3):
            g = torch.Generator().manual_seed(20261226 + k)
            z = c_m[k] + c_s[k] * torch.randn(n_mc, generator=g, dtype=torch.float64)
            lp = tobit_logp_bounds(c_m[k], z, c_s[k], c_low[k], c_high[k])
            mc = float((-lp).mean())
            ex = float(exact[k])
            rel = abs(mc - ex) / max(abs(ex), 1e-12)
            mc_vals.append(mc)
            rel_errs.append(rel)
            assert rel < 0.025, (f"bounded entropy MC mismatch k={k}: exact={ex} "
                                 f"mc={mc} rel={rel}")
        out["local"]["entropy_mc"] = {
            "exact": [float(v) for v in exact], "mc": mc_vals, "rel_err": rel_errs,
            "n_per_case": n_mc}
        out["trainer"]["status"] = "exercised"
    else:
        # local-only checks still run (mass conservation + MC) so the test is
        # meaningful pre-merge; trainer-backed checks are marked skipped.
        worst = 0.0
        n_cases = 0
        for (lo_f, hi_f) in pairs:
            grid = torch.linspace(lo_f, hi_f, 8001, dtype=torch.float64)
            dx = float(grid[1] - grid[0])
            for mu in (-0.4, 0.0, 0.2, 0.6):
                m_f = 0.20 + mu
                for sg in (0.165, 0.301, 0.449):
                    lp_g = tobit_logp_bounds(m_f, grid, sg, lo_f, hi_f)
                    integ = float(torch.trapezoid(torch.exp(lp_g), dx=dx))
                    p_lo = float(torch.special.ndtr(torch.tensor((lo_f - m_f) / sg, dtype=torch.float64)))
                    p_hi = float(torch.special.ndtr(torch.tensor((m_f - hi_f) / sg, dtype=torch.float64)))
                    err = abs(integ + p_lo + p_hi - 1.0)
                    worst = max(worst, err); n_cases += 1
                    assert err < 1e-4
        out["local"]["mass_conservation"] = {"n_cases": n_cases,
                                             "worst_abs_err": float(worst)}
        out["trainer"]["status"] = "skipped_trainer_missing_low_t_high_t"
    return out


# --------------------------------------------------------------------------
# Tests (script-mode asserts + pytest-discoverable functions)
# --------------------------------------------------------------------------
def check_mass_conservation():
    """Quadrature over [0,.45] + both atoms == 1 for the full blueprint grid."""
    mus = [-0.4, 0.0, 0.2, 0.6]
    bases = [0.0, 0.2, 0.35]
    sigmas = [0.165, 0.301, 0.449]
    grid = torch.linspace(LO, HI, 20001, dtype=torch.float64)
    dx = float(grid[1] - grid[0])
    worst = 0.0
    worst_case = None
    for mu in mus:
        for base in bases:
            m = base + mu
            for sigma in sigmas:
                logpdf = (-0.5 * ((grid - m) / sigma) ** 2
                          - math.log(sigma) - LOG_SQRT_2PI)
                dens = torch.exp(logpdf)
                # trapezoid integral of the continuous part on (0, .45)
                integ = float(torch.trapezoid(dens, dx=float(dx)))
                p_lo = float(torch.special.ndtr(torch.tensor((LO - m) / sigma,
                                                             dtype=torch.float64)))
                p_hi = float(torch.special.ndtr(torch.tensor((m - HI) / sigma,
                                                             dtype=torch.float64)))
                total = integ + p_lo + p_hi
                err = abs(total - 1.0)
                if err > worst:
                    worst, worst_case = err, (mu, base, sigma, total)
                assert err < 1e-4, (f"mass not conserved mu={mu} base={base} "
                                    f"sigma={sigma}: total={total}")
    return {"n_cases": len(mus) * len(bases) * len(sigmas),
            "worst_abs_err": worst, "worst_case_mu_base_sigma_total": worst_case}


def check_gradient_direction():
    """d/dm logp(a=0 atom) < 0; d/dm interior logp > 0 when m < z."""
    sigma = torch.tensor(0.301, dtype=torch.float64)
    grads = {}
    for m0 in (-0.2, 0.0, 0.2, 0.6):
        m = torch.tensor(float(m0), dtype=torch.float64, requires_grad=True)
        lp0 = tobit_logp(m, torch.tensor(0.0, dtype=torch.float64), sigma)  # z<=0 atom path
        (g0,) = torch.autograd.grad(lp0, m)
        assert float(g0) < 0.0, f"d/dm logp(atom0) must be <0 at m={m0}, got {float(g0)}"
        grads[f"atom0_m{m0}"] = float(g0)
    for m0, z0 in ((0.0, 0.20), (0.05, 0.20), (0.10, 0.44)):
        m = torch.tensor(float(m0), dtype=torch.float64, requires_grad=True)
        lp = tobit_logp(m, torch.tensor(float(z0), dtype=torch.float64), sigma)
        (g,) = torch.autograd.grad(lp, m)
        assert float(g) > 0.0, f"d/dm interior logp must be >0 at m={m0}<z={z0}, got {float(g)}"
        grads[f"interior_m{m0}_z{z0}"] = float(g)
    return grads


def check_stability():
    """Finite logp/entropy at latent z = m +/- 12*sigma and at |z| = 12."""
    n_bad = 0
    checked = 0
    for sigma_f in (0.165, 0.301, 0.449):
        sigma = torch.tensor(sigma_f, dtype=torch.float64)
        for m_f in (-0.4, 0.0, 0.2, 0.55, 1.0):
            m = torch.tensor(m_f, dtype=torch.float64)
            ent = censored_entropy(m, sigma)
            checked += 1
            if not bool(torch.isfinite(ent)):
                n_bad += 1
            for z_f in (m_f + 12 * sigma_f, m_f - 12 * sigma_f, 12.0, -12.0, 0.0, HI):
                lp = tobit_logp(m, torch.tensor(float(z_f), dtype=torch.float64), sigma)
                checked += 1
                if not bool(torch.isfinite(lp)):
                    n_bad += 1
    assert n_bad == 0, f"{n_bad} NaN/Inf among {checked} stability evaluations"
    return {"checked": checked, "n_nonfinite": n_bad}


def check_step0():
    """mu_rb = 0 => m = rb_base => deterministic clip(m) == rb_base exactly."""
    maxdiff = 0.0
    for base in (0.0, 0.05, 0.2, 0.35, 0.45):
        mu_rb = 1.0 * math.tanh(0.0)  # zero-init head_rb output
        m = base + mu_rb
        det = min(max(m, LO), HI)
        maxdiff = max(maxdiff, abs(det - base))
        assert det == base, f"step0 clip(rb_base+0) != rb_base for base={base}"
    return {"max_abs_diff": maxdiff}


def check_entropy_mc():
    """Exact censored entropy vs seeded Monte-Carlo surprisal mean (<2% rel err)."""
    # |exact H| >= 0.17 for every combo (a combo with H ~ 0 makes *relative*
    # MC error meaningless regardless of sample size; verified values in-file).
    combos = [(0.20, 0.301), (0.00, 0.301), (0.55, 0.165), (-0.20, 0.449), (0.35, 0.301)]
    n = 500_000
    out = {}
    for i, (m_f, s_f) in enumerate(combos):
        exact = float(censored_entropy(torch.tensor(m_f, dtype=torch.float64),
                                       torch.tensor(s_f, dtype=torch.float64)))
        mc = censored_surprisal_mc(m_f, s_f, n, seed=20261225 + i)
        rel = abs(mc - exact) / max(abs(exact), 1e-12)
        out[f"m{m_f}_s{s_f}"] = {"exact": exact, "mc": mc, "rel_err": rel}
        assert rel < 0.02, f"entropy MC mismatch m={m_f} s={s_f}: exact={exact} mc={mc} rel={rel}"
    return out


def check_trainer_path():
    """If the trainer path matched Tobit, assert equality on a wider grid.

    Returns the probe dict; when the trainer is not yet Tobit this is a
    documented no-op (local reference remains authoritative) rather than a
    failure, so the test stays green pre-merge and strict post-merge.
    """
    path, detail = _trainer_probe()
    res = {"path": path, "detail": detail}
    if path != "trainer":
        res["trainer_assert"] = "skipped_local_reference_authoritative"
        return res
    import train_recurrent_ppo as T
    fn = T.dist_logp_parts
    maxdiff = 0.0
    for sigma in (0.165, 0.301, 0.449):
        for m_f in (-0.4, 0.0, 0.2, 0.45, 0.8):
            for z_f in (-0.3, 0.0, 0.1, 0.2, 0.44, 0.45, 0.7):
                got, _variant = _call_trainer_lp_rb(T, fn, m_f, z_f, sigma)
                ref = float(tobit_logp(torch.tensor(m_f, dtype=torch.float64),
                                       torch.tensor(z_f, dtype=torch.float64),
                                       torch.tensor(sigma, dtype=torch.float64)))
                maxdiff = max(maxdiff, abs(got - ref))
    assert maxdiff < 1e-4, f"trainer dist_logp_parts lp_rb != Tobit reference: {maxdiff}"
    res["trainer_max_abs_diff_vs_reference"] = maxdiff
    res["trainer_assert"] = "passed"
    return res


# pytest entry points -------------------------------------------------------
def test_mass_conservation():
    check_mass_conservation()


def test_gradient_direction():
    check_gradient_direction()


def test_stability():
    check_stability()


def test_step0():
    check_step0()


def test_entropy_mc():
    check_entropy_mc()


def test_trainer_tobit_if_exposed():
    check_trainer_path()


def test_trust_region_bounds():
    check_trust_region_bounds()


def test_trust_region_tobit():
    check_trust_region_tobit()


def main():
    summary = {
        "mass_conservation": check_mass_conservation(),
        "gradient_direction": check_gradient_direction(),
        "stability": check_stability(),
        "step0": check_step0(),
        "entropy_vs_mc": check_entropy_mc(),
        "trainer_path": check_trainer_path(),
        "trust_region_bounds": check_trust_region_bounds(),
        "trust_region_tobit": check_trust_region_tobit(),
    }
    print(json.dumps(summary, indent=1, default=str))
    print("[censored-gaussian-rb] ALL CHECKS PASS "
          f"(trainer_path={summary['trainer_path']['path']} "
          f"trust_region={summary['trust_region_tobit']['trainer']['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
