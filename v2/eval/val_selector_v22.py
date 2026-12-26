"""V2.2 Wave2 40-slot stratified Val selector evaluator (deterministic).

Evaluates a policy actor (or the zero-init actor / Rule-Proactive-Queue) on the
40-slot selection panel from `v2/reports/v22_w1_blueprint.json`
(`val_selector.slots`, 8 strata x 5 slots) under deterministic unified-kernel
rollouts in two deployment modes:

  cadence_matched : M_rb=40, M_node=40 residual hold (default cadence,
                    deterministic noiseless limit of the trainer hold rule:
                    at decision macros t % M == 0 read mu_rb / delta_n /
                    delta_b from the actor and hold the realized offset over
                    the block; rb_exec_t = clip(rb_base_t + held_offset) ).
                    Optional cadence_rb/cadence_node overrides (or CLI
                    --cadence-rb/--cadence-node) evaluate at another training
                    cadence, e.g. V2.2b M_rb=131/M_node=64.  The RPQ baseline
                    is prediction-only (residual=0, cadence-independent).
  every_step      : M_rb=1, M_node=1 (deploy check; residual re-read every
                    macro).

Semantics follow `run_v214_proof_of_life.det_eval` and are batch-vectorized
across E slots sharing a padded UnifiedBatch (slots batched by N class: N6
batches use n_eff=6, N32 batches n_eff=32) so 40 slots stay in the 100-180 s
range.  Knockout modes: full | rb_only (dn=db=0) | node_only (mu_rb forced 0)
| rpq (pure rb_base_np, no actor).

Selector objective / guards (V2.2b Wave1-locked checkpoint_objective):
  J_sel = sum_i w_i SLA_v3_i (w_i = 0.025)
  CondA_sel, CondB_sel, N32_sel, N6_sel = weight-normalized group means
  guards (relative to the 40-slot selector RPQ reference, NOT full-160):
    CondA_sel <= sel_RPQ_A + 0.50   (sel_RPQ_A = rpq_ref.weighted_rpq.CondA.slaV3 = 38.941444607074764)
    CondB_sel <= sel_RPQ_B + 0.50   (sel_RPQ_B = rpq_ref.weighted_rpq.CondB.slaV3 = 48.71984202239512)
    floored node-age ratios r_i = (worst_age_i(policy)+10)/(worst_age_i(RPQ)+10):
      max_i r_i <= 1.15   AND   sum_i w_i r_i <= 1.05  (weighted mean, w_i = slot weight)
    guards_pass = condA_ok & condB_ok & age_max_ok & age_mean_ok
  Raw (un-floored) age ratios are still logged for transparency.

RPQ reference (per-slot SLA + worst ages) is computed once by the same
batched deterministic engine in prediction-only mode and cached to
`v2/checkpoints/v22_rpq_ref.json`; every fresh computation cross-checks the
per-slot SLA against the blueprint `rpq_slaV3` values and fails loudly on
mismatch (never a silent fallback).

Anti-leakage: only v35_val_* suites are accepted; any path containing a
locked split token (test/crossnode/ghent/iot_sensor/test_n32) raises.

CLI:
  python v2/eval/val_selector_v22.py --ckpt v2/checkpoints/v22_pilot_best.pt \
      --mode cadence_matched --out v2/checkpoints/selector_eval.json
  (omit --ckpt or pass `zero_init` for the fresh zero-init RPQ-equivalent actor)
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval"):
    _sp = str(ROOT / _p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

BLUEPRINT_PATH = ROOT / "v2" / "reports" / "v22_w1_blueprint.json"
AUDIT_PATH = ROOT / "v2" / "reports" / "v212_audit_m2a_m3.json"
RPQ_REF_PATH = ROOT / "v2" / "checkpoints" / "v22_rpq_ref.json"

TICKS = 6550
M_RB = 40
M_NODE = 40
MODE_CADENCE = {"cadence_matched": (M_RB, M_NODE), "every_step": (1, 1)}
E_BATCH_DEFAULT = 8

# Published full-160 RPQ constants (v212_audit_m2a_m3 part1_aggregates): kept
# for reference only -- NOT the V2.2b guard thresholds (the selector's own
# 40-slot RPQ reference means are used, see below).
FULL160_RPQ_A = 40.71116836056768
FULL160_RPQ_B = 48.07738619960913
GUARD_TOL = 0.50
# Legacy full-160 thresholds (superseded; retained for old-receipt readers).
GUARD_A = FULL160_RPQ_A + GUARD_TOL
GUARD_B = FULL160_RPQ_B + GUARD_TOL
AGE_RATIO_MAX = 1.05  # legacy raw age ratio limit (superseded; raw still logged)
SELECTOR40_RPQ_A = 38.941444607074764
SELECTOR40_RPQ_B = 48.71984202239512
# V2.2b locked relative guards (Wave1 audit selector_guards):
#   CondA_sel <= sel_RPQ_A + GUARD_TOL; CondB_sel <= sel_RPQ_B + GUARD_TOL
#   floored r_i = (worst_age_i + AGE_BONUS_FLOOR)/(worst_age_i(RPQ) + AGE_BONUS_FLOOR)
#   max_i r_i <= AGE_RATIO_MAX_FLOORED; weighted mean sum_i w_i r_i <= AGE_RATIO_MEAN_MAX
AGE_BONUS_FLOOR = 10.0
AGE_RATIO_MAX_FLOORED = 1.15
AGE_RATIO_MEAN_MAX = 1.05

ALLOWED_SUITE_PREFIX = "v35_val_"
FORBIDDEN_TOKENS = ("test", "crossnode", "ghent", "iot_sensor", "test_n32")
PILLAR_KEYS = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
               "pillar_plr_on", "pillar_undel")
RESULT_FLOAT_FIELDS = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
                       "pillar_plr_on", "pillar_undel", "pillar_plr_total",
                       "mean_rb", "mean_mu_rb", "mean_held_rb_offset",
                       "p_rb_eq0", "std_dn", "mean_abs_dn",
                       "worst_node_age_final", "mean_node_age_final")


# --------------------------------------------------------------------- slots
def _assert_val_path(p):
    """Locked-split guard for a resolved Val episode path."""
    import eval_val_v2 as EV
    EV.assert_no_test_path(p)
    low = str(p).replace("\\", "/").lower()
    tail = low.rsplit("/traces/", 1)[-1] if "/traces/" in low else low
    assert tail.startswith(ALLOWED_SUITE_PREFIX), f"non-Val suite path refused: {p}"
    for tok in FORBIDDEN_TOKENS:
        if tok in tail:
            raise ValueError(f"locked token {tok!r} in Val path: {p}")
    return Path(p)


def slot_path(slot):
    suite = str(slot["suite"])
    assert suite.startswith(ALLOWED_SUITE_PREFIX), f"locked/non-Val suite refused: {suite!r}"
    p = ROOT / "data" / "traces" / suite / str(slot["ep"])
    assert p.is_dir(), f"missing Val episode dir: {p}"
    return _assert_val_path(p)


def _fallback_slots_from_audit():
    """Deterministic fallback rule if the blueprint slots list is absent:
    within each of the 8 strata (N6/N32 x derated/faulty x Cond A/B), sort the
    20 audit slots by rpq SLA and take the systematic 5 with stride 4 offset 3
    (indices 3,7,11,15,19).  Documented approximation of the blueprint rule."""
    audit = json.loads(AUDIT_PATH.read_text())["part1_per_slot"]
    strata = {}
    for key, v in audit.items():
        kind = v["kind"]
        suf = "derated" if "derated" in v["suite"] else "faulty"
        st = f"{kind}_{suf}_Cond{v['cond']}"
        strata.setdefault(st, []).append((float(v["rpq"]["slaV3"]), key, v))
    slots = []
    for st in sorted(strata):
        rows = sorted(strata[st], key=lambda t: (t[0], t[1]))
        picked = [rows[i] for i in (3, 7, 11, 15, 19)]
        for _sla, key, v in picked:
            slots.append({"key": key, "suite": v["suite"], "cond": v["cond"],
                          "ep": v["ep"], "rpq_slaV3": float(v["rpq"]["slaV3"]),
                          "stratum": st, "weight": 0.025})
    return slots


def load_slots(blueprint_path=BLUEPRINT_PATH):
    """Load the 40-slot selector panel from the blueprint (fallback rule)."""
    bp = Path(blueprint_path)
    if bp.exists():
        doc = json.loads(bp.read_text())
        slots = doc.get("val_selector", {}).get("slots")
        if slots and len(slots) == 40:
            src = "blueprint:val_selector.slots"
        else:
            slots = _fallback_slots_from_audit()
            src = "fallback_regenerated_rule"
    else:
        slots = _fallback_slots_from_audit()
        src = "fallback_regenerated_rule"
    assert len(slots) == 40, f"selector panel must have 40 slots, got {len(slots)}"
    wsum = float(sum(float(s.get("weight", 0.025)) for s in slots))
    assert abs(wsum - 1.0) < 1e-9, f"selector weights must sum to 1, got {wsum}"
    for s in slots:
        slot_path(s)  # path + locked-split guard
    return slots, src


def _slot_kind(slot):
    suite = str(slot.get("suite", ""))
    if "_N32" in suite or str(slot.get("stratum", "")).startswith("N32"):
        return "N32"
    return "N6"


# ----------------------------------------------------------------- policy I/O
class TorchActorPolicy:
    """Batched deterministic actor wrapper (torch) -> numpy dict outputs."""

    def __init__(self, actor):
        import torch
        self.torch = torch
        self.actor = actor.eval()
        self.dev = next(self.actor.parameters()).device

    def __call__(self, g, x, mask, h):
        torch = self.torch
        with torch.no_grad():
            out = self.actor(
                torch.from_numpy(np.asarray(g, np.float32)).to(self.dev),
                torch.from_numpy(np.asarray(x, np.float32)).to(self.dev),
                torch.from_numpy(np.asarray(mask, np.float32)).to(self.dev),
                torch.from_numpy(np.asarray(h, np.float32)).to(self.dev))
        mu = out.get("mu_rb", out.get("resid_rb"))
        return {
            "mu_rb": mu.cpu().numpy().reshape(-1).astype(np.float64),
            "rb_base": (out["rb_base"].cpu().numpy().reshape(-1).astype(np.float64)
                        if "rb_base" in out else None),
            "delta_n": out["delta_n"].cpu().numpy().astype(np.float64),
            "delta_b": out["delta_b"].cpu().numpy().astype(np.float64),
            "h": out["h"].cpu().numpy().astype(np.float64),
        }


class NumpyActorPolicy:
    """Exported JSON actor wrapper (NumPy forward)."""

    def __init__(self, ref):
        self.ref = ref

    def __call__(self, g, x, mask, h):
        out = self.ref.forward(np.asarray(g, np.float64), np.asarray(x, np.float64),
                               np.asarray(mask, np.float64), np.asarray(h, np.float64))
        mu = out.get("mu_rb", out.get("resid_rb"))
        return {
            "mu_rb": np.asarray(mu, dtype=np.float64).reshape(-1),
            "rb_base": (np.asarray(out["rb_base"], dtype=np.float64).reshape(-1)
                        if out.get("rb_base") is not None else None),
            "delta_n": np.asarray(out["delta_n"], dtype=np.float64),
            "delta_b": np.asarray(out["delta_b"], dtype=np.float64),
            "h": np.asarray(out["h"], dtype=np.float64),
        }


def load_policy(ckpt_path=None):
    """Load a policy from .pt / .json, or a fresh zero-init actor if None."""
    import torch
    from shadownet_v2 import ShadowNetV2ActorCritic
    if ckpt_path is None or str(ckpt_path).lower() in ("zero_init", "zero-init", "none", ""):
        torch.manual_seed(0)
        actor = ShadowNetV2ActorCritic(init_gain=0.0).eval()
        return TorchActorPolicy(actor), {"format": "zero_init_actor", "ckpt": None,
                                         "variant": "full", "init_gain": 0.0}
    p = Path(ckpt_path)
    assert p.exists(), f"checkpoint not found: {p}"
    if p.suffix.lower() == ".json":
        from json_codec import load_from_json
        ref, meta = load_from_json(str(p))
        return NumpyActorPolicy(ref), {"format": "json", "ckpt": str(p),
                                       "meta": meta if isinstance(meta, dict) else {}}
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "net_state_dict" in ck:
        sd, schema = ck["net_state_dict"], "net_state_dict"
    elif isinstance(ck, dict) and "model" in ck:
        sd, schema = ck["model"], "model"
    else:
        sd, schema = ck, "raw_state_dict"
    assert isinstance(sd, dict), f"unrecognized checkpoint payload in {p}"
    actor = ShadowNetV2ActorCritic()
    target = actor.state_dict()
    actor_sd = {}
    for k, v in sd.items():
        if k.startswith("actor."):
            actor_sd[k[len("actor."):]] = v
        elif k in target:
            actor_sd[k] = v
    missing, unexpected = actor.load_state_dict(actor_sd, strict=False)
    assert not unexpected, f"unexpected actor keys in {p}: {unexpected}"
    bad_missing = [k for k in missing if not k.startswith("critic")]
    assert not bad_missing, f"missing actor keys in {p}: {bad_missing}"
    actor.eval()
    info = {"format": "pt", "ckpt": str(p), "state_schema": schema,
            "missing_critic_keys_ignored": [k for k in missing],
            "update": ck.get("update") if isinstance(ck, dict) else None,
            "config": ck.get("config") if isinstance(ck, dict) else None}
    return TorchActorPolicy(actor), info


# --------------------------------------------------------------- core batched
def run_env_eval(env, policy, mode="full", cadence_rb=M_RB, cadence_node=M_NODE,
                 phase_macros=None, rb_trust_region=False):
    """Deterministic evaluation on an already-reset VecEdgeEnv (E envs).

    policy=None selects RPQ prediction-only (rb_base_np, dn=db=0); otherwise
    a callable returning dict mu_rb/rb_base/delta_n/delta_b/h.
    mode: full | rb_only (dn=db=0) | node_only (mu_rb held at 0).
    rb_trust_region (V2.2c, default False = legacy): when True, the executed
    rb is clipped per env to the causal state-dependent finite-buffer bounds
    low = 0.65*rb_base if b_cap>0 else 0.0,
    high = min(0.45, rb_base+0.10) if b_cap>0 else 0.45
    (the rpq branch policy=None is unaffected: rb_det == rb_base).
    Returns dict{"per_env": [...], "phase_records": [...] (if phase_macros)}.
    """
    import eval_val_v2 as EV
    from rb_base import rb_base_np

    assert mode in ("full", "rb_only", "node_only", "rpq"), f"bad mode {mode!r}"
    if policy is None:
        mode = "rpq"
    cadence_rb = int(cadence_rb)
    cadence_node = int(cadence_node)
    assert cadence_rb >= 1 and cadence_node >= 1
    E = env.E
    Ne = env._ub.n_max
    ticks = env.ticks
    ema = np.zeros((E, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(E), "tokens": np.zeros(E)}
    h = np.zeros((E, 32))
    held_rb_offset = np.zeros(E, dtype=np.float64)
    held_dn = np.zeros((E, Ne), dtype=np.float64)
    held_db = np.zeros((E, Ne), dtype=np.float64)
    dec_rb = np.zeros(E, dtype=np.int64)
    dec_node = np.zeros(E, dtype=np.int64)
    rows_rb, rows_mu, rows_off, rows_dnabs, rows_dnsign, rows_alive = [], [], [], [], [], []
    boundary = []  # list of (macro_idx, [metrics per env], ages, peak_qb)
    is_rpq = (policy is None)
    max_iter = ticks // 5 + 5
    for t in range(max_iter):
        done_now = env.done_flag.astype(bool)
        if done_now.all():
            break
        alive = ~done_now
        g, x = EV.obs_from_env(env, ema, prev)
        mask = env.node_mask[:, :Ne].astype(np.float64)
        if is_rpq:
            rb_base = np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1)
            mu_rb = np.zeros(E)
            delta_n = np.zeros((E, Ne))
            delta_b = np.zeros((E, Ne))
            h_new = h
        else:
            out = policy(g, x, mask, h)
            h_new = np.asarray(out["h"], dtype=np.float64)
            mu_rb = np.asarray(out["mu_rb"], dtype=np.float64).reshape(-1)
            rb_base = (np.asarray(out["rb_base"], dtype=np.float64).reshape(-1)
                       if out.get("rb_base") is not None else
                       np.asarray(rb_base_np(g, x, mask), dtype=np.float64).reshape(-1))
            delta_n = np.asarray(out["delta_n"], dtype=np.float64).reshape(E, Ne)
            delta_b = np.asarray(out["delta_b"], dtype=np.float64).reshape(E, Ne)
        if rb_trust_region and not is_rpq:
            _bcap = np.asarray(env.b_cap, dtype=np.float64).reshape(-1)[:E]
            low = np.where(_bcap > 0, 0.65 * rb_base, 0.0)
            high = np.where(_bcap > 0, np.minimum(0.45, rb_base + 0.10), 0.45)
        else:
            low, high = 0.0, 0.45
        h = np.where(alive[:, None], h_new, h)
        if is_rpq:
            used_off = np.zeros(E)
            mu_raw = np.zeros(E)
            off_eff = np.zeros(E)
            dn = np.zeros((E, Ne))
            db = np.zeros((E, Ne))
        else:
            dec_rb_now = alive & ((t % cadence_rb) == 0)
            new_off = np.clip(rb_base + mu_rb, low, high) - rb_base
            if mode == "node_only":
                new_off = np.zeros(E)
            held_rb_offset = np.where(dec_rb_now, new_off, held_rb_offset)
            used_off = np.zeros(E) if mode == "node_only" else held_rb_offset
            mu_raw = np.zeros(E) if mode == "node_only" else mu_rb
            off_eff = used_off
            dec_node_now = alive & ((t % cadence_node) == 0)
            held_dn = np.where(dec_node_now[:, None], delta_n, held_dn)
            held_db = np.where(dec_node_now[:, None], delta_b, held_db)
            dn = held_dn.copy()
            db = held_db.copy()
            if mode == "rb_only":
                dn = np.zeros_like(dn)
                db = np.zeros_like(db)
            dec_rb += dec_rb_now.astype(np.int64)
            dec_node += dec_node_now.astype(np.int64)
        rb_det = np.clip(rb_base + used_off, low, high)
        nn_f = np.maximum(1.0, env.active_n.astype(np.float64))
        dn_abs = (np.abs(dn) * mask).sum(1) / nn_f
        dn_sign = (dn * mask).sum(1) / nn_f
        rows_rb.append(rb_det.copy())
        rows_mu.append(mu_raw.copy())
        rows_off.append(off_eff.copy())
        rows_dnabs.append(dn_abs.copy())
        rows_dnsign.append(dn_sign.copy())
        rows_alive.append(alive.copy())
        delta_rb = rb_det - 0.20
        rb_c = np.where(alive, np.clip(delta_rb, -0.20, 0.65), 0.0)
        dn_c = np.zeros((E, Ne))
        db_c = np.zeros((E, Ne))
        for e in range(E):
            n = int(min(env.active_n[e], Ne))
            if alive[e] and n > 0:
                dn_c[e, :n] = np.clip(dn[e, :n], -2.0, 2.0)
                db_c[e, :n] = np.clip(db[e, :n], -2.0, 2.0)
        env._ub.step(rb_c, dn_c, db_c)
        env._advance_clock()
        if phase_macros and ((t + 1) % int(phase_macros) == 0):
            ms, ages, peak_qb = [], [], []
            for e in range(E):
                ms.append(env._ub.metrics(e))
                n = int(env.active_n[e])
                ages.append(env.sh_hn[e, :n].astype(np.float64).copy() if n else np.zeros(0))
                peak_qb.append(float(env.sh_qb[e, :n].max()) if n else 0.0)
            boundary.append((t + 1, ms, ages, peak_qb))
    rb_arr = np.array(rows_rb, dtype=np.float64)
    mu_arr = np.array(rows_mu, dtype=np.float64)
    off_arr = np.array(rows_off, dtype=np.float64)
    dna_arr = np.array(rows_dnabs, dtype=np.float64)
    dns_arr = np.array(rows_dnsign, dtype=np.float64)
    alive_arr = np.array(rows_alive, dtype=bool)
    per_env = []
    for e in range(E):
        m = env._ub.metrics(e)
        r = {k: float(m[k]) for k in PILLAR_KEYS}
        r["pillar_plr_total"] = r["pillar_plr_off"] + r["pillar_plr_on"]
        n_act = int(env.active_n[e])
        ages = env.sh_hn[e, :n_act].astype(np.float64) if n_act else np.zeros(0)
        r["worst_node_age_final"] = float(ages.max()) if ages.size else 0.0
        r["mean_node_age_final"] = float(ages.mean()) if ages.size else 0.0
        al = alive_arr[:, e] if alive_arr.size else np.zeros(0, dtype=bool)
        if al.any():
            rbv = rb_arr[al, e]
            r["mean_rb"] = float(np.mean(rbv))
            r["p_rb_eq0"] = float(np.mean(rbv == 0.0))
            r["mean_mu_rb"] = float(np.mean(mu_arr[al, e]))
            r["mean_held_rb_offset"] = float(np.mean(off_arr[al, e]))
            r["std_dn"] = float(np.std(dna_arr[al, e]))
            r["mean_abs_dn"] = float(np.mean(dna_arr[al, e]))
            r["mean_dn_signed"] = float(np.mean(dns_arr[al, e]))
        else:
            r.update({"mean_rb": 0.0, "p_rb_eq0": 0.0, "mean_mu_rb": 0.0,
                      "mean_held_rb_offset": 0.0, "std_dn": 0.0,
                      "mean_abs_dn": 0.0, "mean_dn_signed": 0.0})
        r["n_alive_macros"] = int(al.sum())
        r["decision_rb_steps"] = int(dec_rb[e])
        r["decision_node_steps"] = int(dec_node[e])
        r["mode"] = mode
        r["cadence_rb"] = cadence_rb
        r["cadence_node"] = cadence_node
        r["eval_cadence_kind"] = ("every_step" if cadence_rb == 1 and cadence_node == 1
                                  else "cadence_matched")
        r["rb_trust_region"] = bool(rb_trust_region)
        if "conservation_err" in m:
            r["conservation_err"] = float(m["conservation_err"])
        per_env.append(r)
    phase_records = None
    if phase_macros and boundary:
        phase_records = []
        prev_metrics = None
        prev_rows = 0
        for pi, (mrow, ms, ages, peak_qb) in enumerate(boundary):
            pr = {"phase": pi + 1, "macro_end": int(mrow)}
            for e in range(E):
                m = ms[e]
                pe = {"slaV3_cum": float(m["slaV3"]),
                      "slaV3_phase": float(m["slaV3"]) if prev_metrics is None else float(
                          m["slaV3"] - prev_metrics[e]["slaV3"]),
                      "plr_cum": float(m["plr"]),
                      "plr_phase": float(m["plr"]) if prev_metrics is None else float(
                          m["plr"] - prev_metrics[e]["plr"]),
                      "pillar_undel_cum": float(m["pillar_undel"]),
                      "pillar_fresh_cum": float(m["pillar_fresh"]),
                      "pillar_back_cum": float(m["pillar_back"]),
                      "pillar_plr_off_cum": float(m["pillar_plr_off"]),
                      "pillar_plr_on_cum": float(m["pillar_plr_on"]),
                      "worst_node_age": float(ages[e].max()) if ages[e].size else 0.0,
                      "mean_node_age": float(ages[e].mean()) if ages[e].size else 0.0,
                      "peak_qb": float(peak_qb[e])}
                seg = slice(prev_rows, mrow)
                al_seg = alive_arr[seg, e] if alive_arr.size else np.zeros(0, dtype=bool)
                if al_seg.any():
                    pe["mean_rb_phase"] = float(np.mean(rb_arr[seg, e][al_seg]))
                    pe["std_rb_phase"] = float(np.std(rb_arr[seg, e][al_seg]))
                    pe["mean_mu_rb_phase"] = float(np.mean(mu_arr[seg, e][al_seg]))
                    pe["mean_dn_abs_phase"] = float(np.mean(dna_arr[seg, e][al_seg]))
                    pe["mean_dn_signed_phase"] = float(np.mean(dns_arr[seg, e][al_seg]))
                else:
                    pe.update({"mean_rb_phase": 0.0, "std_rb_phase": 0.0,
                               "mean_mu_rb_phase": 0.0, "mean_dn_abs_phase": 0.0,
                               "mean_dn_signed_phase": 0.0})
                pe["p_rb_eq0_phase"] = float(np.mean(rb_arr[seg, e][al_seg] == 0.0)) if al_seg.any() else 0.0
                pr[f"env{e}"] = pe
            phase_records.append(pr)
            prev_metrics = ms
            prev_rows = mrow
    return {"per_env": per_env, "phase_records": phase_records,
            "rb_trust_region": bool(rb_trust_region)}


def _make_env_paths(items):
    import eval_val_v2 as EV
    from vec_edge_env import VecEdgeEnv
    E = len(items)
    specs = []
    for it in items:
        path = _assert_val_path(it["path"])
        specs.append((path, EV._cond_kw(it["cond"])))
    env = VecEdgeEnv(n_envs=E, n_max=64, ticks=TICKS)
    env.reset_from_v1_paths(specs)
    return env


def _run_path_batch(items, policy, mode, cadence_rb, cadence_node,
                    rb_trust_region=False):
    env = _make_env_paths(items)
    try:
        res = run_env_eval(env, policy, mode=mode, cadence_rb=cadence_rb,
                           cadence_node=cadence_node,
                           rb_trust_region=rb_trust_region)
    finally:
        del env
        gc.collect()
    return res["per_env"]


def eval_slots(slots, policy=None, mode="full", mode_cadence="cadence_matched",
               E_batch=E_BATCH_DEFAULT, progress=False, timer=None,
               cadence_rb=None, cadence_node=None, rb_trust_region=False):
    """Evaluate slots (blueprint dicts) batched by N class. Returns {key: result}.

    cadence_rb/cadence_node optionally override MODE_CADENCE[mode_cadence]
    (used by eval_v22_pilot for the V2.2b training cadence M=131/64).
    """
    assert mode in ("full", "rb_only", "node_only", "rpq")
    if policy is None:
        mode = "rpq"
    _base_rb, _base_nd = MODE_CADENCE[mode_cadence]
    cadence_rb = int(_base_rb if cadence_rb is None else cadence_rb)
    cadence_node = int(_base_nd if cadence_node is None else cadence_node)
    items = []
    for s in slots:
        p = slot_path(s)
        items.append({"key": s["key"], "path": p, "cond": s["cond"],
                      "suite": s["suite"], "ep": s["ep"], "kind": _slot_kind(s)})
    out = {}
    for kind in ("N6", "N32"):
        sub = [it for it in items if it["kind"] == kind]
        for i0 in range(0, len(sub), int(E_batch)):
            chunk = sub[i0:i0 + int(E_batch)]
            t0 = time.time()
            rows = _run_path_batch(chunk, policy, mode, cadence_rb, cadence_node,
                                   rb_trust_region=rb_trust_region)
            for it, r in zip(chunk, rows):
                out[it["key"]] = r
            if timer is not None:
                timer.append({"kind": kind, "n": len(chunk), "wall_s": round(time.time() - t0, 3)})
            if progress:
                print(f"[selector] batch kind={kind} n={len(chunk)} "
                      f"wall={time.time() - t0:.2f}s "
                      f"sla={[round(r['slaV3'], 3) for r in rows]}", flush=True)
    return out


def eval_episode_arrays(batch, policy=None, mode="full", mode_cadence="cadence_matched",
                        ticks=TICKS, phase_macros=None, cadence_rb=None, cadence_node=None,
                        rb_trust_region=False):
    """Deterministic eval on an in-RAM episode batch (e.g. Module D probe).

    cadence_rb/cadence_node optionally override MODE_CADENCE[mode_cadence].
    """
    from vec_edge_env import VecEdgeEnv
    if policy is None:
        mode = "rpq"
    _base_rb, _base_nd = MODE_CADENCE[mode_cadence]
    cadence_rb = int(_base_rb if cadence_rb is None else cadence_rb)
    cadence_node = int(_base_nd if cadence_node is None else cadence_node)
    E = int(batch["active_n"].shape[0])
    env = VecEdgeEnv(n_envs=E, n_max=48, ticks=int(ticks))
    b = {k: batch[k] for k in ("arrivals_new", "arrivals_back", "outages", "capacity",
                               "b_cap", "active_n", "condB", "delay_ticks", "loss_pct")
         if k in batch}
    env.reset_from_episode_arrays(b)
    try:
        res = run_env_eval(env, policy, mode=mode, cadence_rb=cadence_rb,
                           cadence_node=cadence_node, phase_macros=phase_macros,
                           rb_trust_region=rb_trust_region)
    finally:
        del env
        gc.collect()
    return res


# --------------------------------------------------------------- RPQ reference
def compute_rpq_reference(slots=None, E_batch=E_BATCH_DEFAULT, progress=False):
    """Run RPQ prediction-only (rb_base_np, dn=db=0) on every slot, batched."""
    if slots is None:
        slots, _ = load_slots()
    t0 = time.time()
    res = eval_slots(slots, policy=None, mode="rpq", mode_cadence="every_step",
                     E_batch=E_batch, progress=progress)
    t_wall = time.time() - t0
    # Cross-check per-slot SLA against the blueprint rpq_slaV3 values.
    diffs = {}
    for s in slots:
        k = s["key"]
        diffs[k] = float(res[k]["slaV3"]) - float(s["rpq_slaV3"])
    max_abs = max(abs(v) for v in diffs.values()) if diffs else 0.0
    return {
        "module": "v22_rpq_ref",
        "cadence_note": ("RPQ prediction-only: rb_det = clip(rb_base_np, 0, 0.45) every macro, "
                         "dn=db=0; has no residual head so the reference is cadence-independent "
                         "(evaluated in every_step mode and reused for both modes' age guards)."),
        "n_slots": len(slots),
        "per_slot": res,
        "blueprint_rpq_sla_crosscheck": {
            "max_abs_diff": float(max_abs),
            "diff_by_slot": {k: v for k, v in diffs.items() if abs(v) > 1e-9},
        },
        "weighted_rpq": _weighted_groups(slots, res),
        "wall_s": float(t_wall),
    }


def write_rpq_reference(ref, path=RPQ_REF_PATH):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(ref, indent=0))
    tmp.replace(p)
    return p


def get_rpq_reference(slots=None, cache_path=RPQ_REF_PATH, refresh=False,
                      E_batch=E_BATCH_DEFAULT, progress=False, assert_calibration=True):
    """Return RPQ reference dict: cached per-slot + check blueprint calibration."""
    if slots is None:
        slots, _ = load_slots()
    keys = [s["key"] for s in slots]
    ref = None
    cp = Path(cache_path) if cache_path else None
    if not refresh and cp is not None and cp.exists():
        try:
            doc = json.loads(cp.read_text())
            if doc.get("module") == "v22_rpq_ref" and all(k in doc.get("per_slot", {}) for k in keys):
                ref = doc
                ref["source"] = "cache:" + str(cp)
        except Exception:
            ref = None
    if ref is None:
        ref = compute_rpq_reference(slots, E_batch=E_batch, progress=progress)
        ref["source"] = "computed"
        if cp is not None:
            write_rpq_reference(ref, cp)
    # Always verify calibration against the blueprint (even for a cache hit).
    diffs = [float(ref["per_slot"][s["key"]]["slaV3"]) - float(s["rpq_slaV3"]) for s in slots]
    max_abs = max(abs(v) for v in diffs) if diffs else 0.0
    ref["blueprint_calibration_max_abs_diff"] = float(max_abs)
    if assert_calibration and max_abs > 1e-6:
        raise RuntimeError(
            f"RPQ reference/blueprint rpq_slaV3 mismatch: max_abs_diff={max_abs:.6g} "
            f"(slots with diff > 1e-6: "
            f"{[(s['key'], d) for s, d in zip(slots, diffs) if abs(d) > 1e-6][:5]})")
    return ref


# ---------------------------------------------------------------- aggregation
def _wmean(slots, values, field):
    wsum = 0.0
    acc = 0.0
    for s in slots:
        w = float(s.get("weight", 0.025))
        wsum += w
        acc += w * float(values[s["key"]][field])
    return float(acc / wsum) if wsum > 0 else float("nan")


def _group_stats(slots, values, group_slots):
    fields = list(RESULT_FLOAT_FIELDS)
    agg = {"n": len(group_slots)}
    for f in fields:
        agg[f] = _wmean(group_slots, values, f) if group_slots else float("nan")
    w = [float(s.get("weight", 0.025)) for s in group_slots]
    agg["weight_sum"] = float(sum(w))
    agg["worst_node_age_max"] = float(max((values[s["key"]]["worst_node_age_final"]
                                           for s in group_slots), default=float("nan")))
    return agg


def _weighted_groups(slots, values):
    groups = {
        "overall": list(slots),
        "CondA": [s for s in slots if s["cond"] == "A"],
        "CondB": [s for s in slots if s["cond"] == "B"],
        "N6": [s for s in slots if _slot_kind(s) == "N6"],
        "N32": [s for s in slots if _slot_kind(s) == "N32"],
    }
    strata = sorted({s["stratum"] for s in slots})
    out = {g: _group_stats(slots, values, gs) for g, gs in groups.items()}
    out["by_stratum"] = {st: _group_stats(slots, values, [s for s in slots if s["stratum"] == st])
                         for st in strata}
    return out


def evaluate_selector(policy, mode="cadence_matched", slots=None, rpq_ref=None,
                      E_batch=E_BATCH_DEFAULT, progress=False, step0_check=False,
                      tag=None, cadence_rb=None, cadence_node=None,
                      rb_trust_region=False):
    """Full selector evaluation: per-slot results, weighted means, RPQ guards.

    cadence_rb / cadence_node optionally override MODE_CADENCE[mode] (e.g.
    V2.2b training cadence M_rb=131 / M_node=64).  Defaults keep the original
    cadence_matched (40/40) / every_step (1/1) behavior unchanged.
    """
    t0 = time.time()
    if slots is None:
        slots, slots_src = load_slots()
    else:
        slots_src = "caller_supplied"
    assert mode in MODE_CADENCE, f"bad selector mode {mode!r}"
    eff_rb = int(MODE_CADENCE[mode][0] if cadence_rb is None else cadence_rb)
    eff_node = int(MODE_CADENCE[mode][1] if cadence_node is None else cadence_node)
    assert eff_rb >= 1 and eff_node >= 1, f"bad cadence {eff_rb}/{eff_node}"
    timer = []
    res = eval_slots(slots, policy=policy, mode="full", mode_cadence=mode,
                     E_batch=E_batch, progress=progress, timer=timer,
                     cadence_rb=eff_rb, cadence_node=eff_node,
                     rb_trust_region=rb_trust_region)
    t_eval = time.time() - t0
    if rpq_ref is None:
        rpq_ref = get_rpq_reference(slots, progress=progress)
    # NaN / finiteness check
    nan_fields = []
    for s in slots:
        for f in RESULT_FLOAT_FIELDS:
            v = res[s["key"]].get(f)
            if v is None or not np.isfinite(float(v)):
                nan_fields.append((s["key"], f))
    aggs = _weighted_groups(slots, res)
    rpq_aggs = _weighted_groups(slots, rpq_ref["per_slot"])
    # ---- V2.2b locked guards ------------------------------------------------
    # Relative Cond-A/Cond-B thresholds: sel_RPQ = rpq_ref.weighted_rpq.Cond{A,B}.slaV3
    # (the 40-slot selector's own RPQ means, NOT the full-160 constants).
    condA = aggs["CondA"]["slaV3"]
    condB = aggs["CondB"]["slaV3"]
    wr = rpq_ref.get("weighted_rpq") if isinstance(rpq_ref, dict) else None
    if isinstance(wr, dict) and "CondA" in wr and "CondB" in wr:
        sel_rpq_a = float(wr["CondA"]["slaV3"])
        sel_rpq_b = float(wr["CondB"]["slaV3"])
        sel_rpq_src = "rpq_ref.weighted_rpq"
        if len(slots) == 40:
            assert abs(sel_rpq_a - SELECTOR40_RPQ_A) < 1e-6, (
                f"rpq_ref.weighted_rpq.CondA={sel_rpq_a} != selector40 {SELECTOR40_RPQ_A}")
            assert abs(sel_rpq_b - SELECTOR40_RPQ_B) < 1e-6, (
                f"rpq_ref.weighted_rpq.CondB={sel_rpq_b} != selector40 {SELECTOR40_RPQ_B}")
    else:
        # Fallback for caller-supplied partial refs (no weighted_rpq block):
        # compute the RPQ group means from the same per-slot frame.
        _ca = float(rpq_aggs["CondA"]["slaV3"])
        _cb = float(rpq_aggs["CondB"]["slaV3"])
        sel_rpq_a = _ca if np.isfinite(_ca) else float(SELECTOR40_RPQ_A)
        sel_rpq_b = _cb if np.isfinite(_cb) else float(SELECTOR40_RPQ_B)
        sel_rpq_src = "computed_from_rpq_ref_per_slot"
    guard_a_thr = float(sel_rpq_a + GUARD_TOL)
    guard_b_thr = float(sel_rpq_b + GUARD_TOL)
    guard_condA = {
        "value": float(condA), "threshold": guard_a_thr,
        "sel_rpq": float(sel_rpq_a), "sel_rpq_source": sel_rpq_src,
        "tolerance": float(GUARD_TOL),
        "ok": bool(condA <= guard_a_thr),
        "margin": float(guard_a_thr - condA),
        "rule": "CondA_sel <= sel_RPQ_A + 0.50",
    }
    guard_condB = {
        "value": float(condB), "threshold": guard_b_thr,
        "sel_rpq": float(sel_rpq_b), "sel_rpq_source": sel_rpq_src,
        "tolerance": float(GUARD_TOL),
        "ok": bool(condB <= guard_b_thr),
        "margin": float(guard_b_thr - condB),
        "rule": "CondB_sel <= sel_RPQ_B + 0.50",
    }
    condA_ok = bool(guard_condA["ok"])
    condB_ok = bool(guard_condB["ok"])

    # Floored node-age guards:
    #   r_i = (worst_age_i(policy) + 10) / (worst_age_i(RPQ) + 10)
    #   max_i r_i <= 1.15  AND  sum_i w_i r_i <= 1.05 (weighted mean)
    age_ratios_raw = {}
    age_ratios_floored = {}
    age_violations_floored = []
    raw_violations_legacy = []
    zero_rpq_age = []
    wsum = 0.0
    flo_num = 0.0
    raw_num = 0.0
    for s in slots:
        k = s["key"]
        w = float(s.get("weight", 0.025))
        pol_w = float(res[k]["worst_node_age_final"])
        rpq_w = float(rpq_ref["per_slot"][k]["worst_node_age_final"])
        if rpq_w > 0.0:
            raw = pol_w / rpq_w
        elif pol_w <= 1e-12:
            raw = 1.0
        else:
            raw = float("inf")
            zero_rpq_age.append(k)
        flo = float((pol_w + AGE_BONUS_FLOOR) / (rpq_w + AGE_BONUS_FLOOR))
        age_ratios_raw[k] = float(raw)
        age_ratios_floored[k] = float(flo)
        wsum += w
        flo_num += w * flo
        raw_num += w * raw
        if flo > AGE_RATIO_MAX_FLOORED:
            age_violations_floored.append({
                "key": k, "policy_worst_age": pol_w, "rpq_worst_age": rpq_w,
                "floored_ratio": float(flo), "raw_ratio": float(raw)})
        if raw > AGE_RATIO_MAX:
            raw_violations_legacy.append({
                "key": k, "policy_worst_age": pol_w, "rpq_worst_age": rpq_w,
                "raw_ratio": float(raw)})
    worst_key_flo = max(age_ratios_floored, key=lambda k: age_ratios_floored[k])
    worst_key_raw = max(age_ratios_raw, key=lambda k: age_ratios_raw[k])
    flo_weighted_mean = float(flo_num / wsum) if wsum > 0 else float("nan")
    raw_weighted_mean = float(raw_num / wsum) if wsum > 0 else float("nan")
    age_max_ok = bool(len(age_violations_floored) == 0)
    age_mean_ok = bool(flo_weighted_mean <= AGE_RATIO_MEAN_MAX)
    guard_age_max = {
        "ratio_max": float(age_ratios_floored[worst_key_flo]),
        "floored_ratio_max": float(age_ratios_floored[worst_key_flo]),
        "threshold": float(AGE_RATIO_MAX_FLOORED),
        "ratio_max_limit": float(AGE_RATIO_MAX_FLOORED),
        "margin": float(AGE_RATIO_MAX_FLOORED - age_ratios_floored[worst_key_flo]),
        "worst_slot": worst_key_flo,
        "policy_worst_age": float(res[worst_key_flo]["worst_node_age_final"]),
        "rpq_worst_age": float(rpq_ref["per_slot"][worst_key_flo]["worst_node_age_final"]),
        "ok": age_max_ok,
        "n_violations": len(age_violations_floored),
        "violations": age_violations_floored[:20],
        "age_floor": float(AGE_BONUS_FLOOR),
        "rule": "r_i=(worst_age_i(policy)+10)/(worst_age_i(RPQ)+10); max_i r_i <= 1.15",
    }
    guard_age_mean = {
        "floored_ratio_weighted_mean": flo_weighted_mean,
        "weighted_mean": flo_weighted_mean,
        "threshold": float(AGE_RATIO_MEAN_MAX),
        "margin": float(AGE_RATIO_MEAN_MAX - flo_weighted_mean),
        "weights_sum": float(wsum),
        "ok": age_mean_ok,
        "age_floor": float(AGE_BONUS_FLOOR),
        "rule": "sum_i w_i r_i <= 1.05 (w_i=slot weight, sum=1)",
    }
    guard_age_raw = {
        "raw_ratio_max": float(age_ratios_raw[worst_key_raw]),
        "raw_ratio_max_slot": worst_key_raw,
        "raw_ratio_mean_weighted": raw_weighted_mean,
        "legacy_raw_limit": float(AGE_RATIO_MAX),
        "legacy_raw_ok": bool(len(raw_violations_legacy) == 0),
        "n_raw_violations_legacy": len(raw_violations_legacy),
        "raw_violations_legacy": raw_violations_legacy[:20],
        "note": "raw (un-floored) ratios logged for transparency only; V2.2b guards are floored",
        "rpq_zero_age_slots": zero_rpq_age,
    }
    # Backwards-compatible merged "age" block (floored guard is authoritative).
    guard_age = {
        "ratio_max": float(age_ratios_floored[worst_key_flo]),
        "ratio_max_limit": float(AGE_RATIO_MAX_FLOORED),
        "threshold": float(AGE_RATIO_MAX_FLOORED),
        "worst_slot": worst_key_flo,
        "policy_worst_age": float(res[worst_key_flo]["worst_node_age_final"]),
        "rpq_worst_age": float(rpq_ref["per_slot"][worst_key_flo]["worst_node_age_final"]),
        "ok": age_max_ok,
        "n_violations": len(age_violations_floored),
        "violations": age_violations_floored[:20],
        "weighted_mean": flo_weighted_mean,
        "weighted_mean_limit": float(AGE_RATIO_MEAN_MAX),
        "weighted_mean_ok": age_mean_ok,
        "raw_ratio_max": float(age_ratios_raw[worst_key_raw]),
        "raw_ratio_mean_weighted": raw_weighted_mean,
        "raw_ratio_max_limit_legacy": float(AGE_RATIO_MAX),
        "rpq_zero_age_slots": zero_rpq_age,
        "age_floor": float(AGE_BONUS_FLOOR),
        "max": guard_age_max, "mean": guard_age_mean, "raw": guard_age_raw,
    }
    guards_pass = bool(condA_ok and condB_ok and age_max_ok and age_mean_ok)
    guard_thresholds = {
        "condA": guard_a_thr, "condB": guard_b_thr,
        "sel_rpq_A": float(sel_rpq_a), "sel_rpq_B": float(sel_rpq_b),
        "sel_rpq_source": sel_rpq_src,
        "tolerance": float(GUARD_TOL),
        "age_floor": float(AGE_BONUS_FLOOR),
        "age_max_floored": float(AGE_RATIO_MAX_FLOORED),
        "age_mean_floored": float(AGE_RATIO_MEAN_MAX),
    }
    guard_margins = {
        "condA": float(guard_a_thr - condA),
        "condB": float(guard_b_thr - condB),
        "age_max": float(AGE_RATIO_MAX_FLOORED - age_ratios_floored[worst_key_flo]),
        "age_mean": float(AGE_RATIO_MEAN_MAX - flo_weighted_mean),
    }
    guards = {
        "condA": guard_condA, "condB": guard_condB,
        "age": guard_age,
        "age_max": guard_age_max, "age_mean": guard_age_mean, "age_raw": guard_age_raw,
        "condA_ok": condA_ok, "condB_ok": condB_ok,
        "age_max_ok": age_max_ok, "age_mean_ok": age_mean_ok,
        "guards_pass": guards_pass, "all_pass": guards_pass,
        "thresholds": guard_thresholds, "margins": guard_margins,
    }
    result = {
        "module": "val_selector_v22",
        "tag": tag,
        "mode": mode,
        "cadence_rb": eff_rb,
        "cadence_node": eff_node,
        "rb_trust_region": bool(rb_trust_region),
        "n_slots": len(slots),
        "slot_source": slots_src,
        "objective": "J_sel = sum_i w_i SLA_i (w=0.025); lower is better",
        "J_sel": float(aggs["overall"]["slaV3"]),
        "CondA_sel": float(condA),
        "CondB_sel": float(condB),
        "N6_sel": float(aggs["N6"]["slaV3"]),
        "N32_sel": float(aggs["N32"]["slaV3"]),
        "condA_ok": condA_ok, "condB_ok": condB_ok,
        "age_max_ok": age_max_ok, "age_mean_ok": age_mean_ok,
        "guards_pass": guards_pass,
        "guard_thresholds": guard_thresholds,
        "guard_margins": guard_margins,
        "aggregates": aggs,
        "rpq_reference": {
            "source": rpq_ref.get("source", "caller_supplied"),
            "J_sel": float(rpq_aggs["overall"]["slaV3"]),
            "CondA_sel": float(rpq_aggs["CondA"]["slaV3"]),
            "CondB_sel": float(rpq_aggs["CondB"]["slaV3"]),
            "N32_sel": float(rpq_aggs["N32"]["slaV3"]),
            "N6_sel": float(rpq_aggs["N6"]["slaV3"]),
            "blueprint_calibration_max_abs_diff": rpq_ref.get("blueprint_calibration_max_abs_diff"),
            "blueprint_selector40_rpq_means": {"CondA": SELECTOR40_RPQ_A,
                                               "CondB": SELECTOR40_RPQ_B},
            "guard_thresholds_relative": guard_thresholds,
            "guard_constants_full160_legacy": {"CondA": FULL160_RPQ_A, "CondB": FULL160_RPQ_B,
                                               "tolerance": GUARD_TOL,
                                               "note": "legacy full-160 constants; NOT used by V2.2b guards"},
            "guard_constants_full160": {"CondA": FULL160_RPQ_A, "CondB": FULL160_RPQ_B,
                                        "tolerance": GUARD_TOL},
        },
        "guards": guards,
        "n_nan_fields": len(nan_fields),
        "nan_fields": nan_fields[:20],
        "finite": bool(len(nan_fields) == 0),
        "status": ("COMPLETE" if (len(nan_fields) == 0 and guards_pass)
                   else ("COMPLETE_GUARDS_FAILED" if len(nan_fields) == 0 else "FAIL_NAN")),
        "per_slot": res,
        "age_ratios_vs_rpq": age_ratios_raw,
        "age_ratios_floored_vs_rpq": age_ratios_floored,
        "age_ratio_max_raw": float(age_ratios_raw[worst_key_raw]),
        "age_ratio_max_floored": float(age_ratios_floored[worst_key_flo]),
        "age_ratio_weighted_mean_floored": flo_weighted_mean,
        "age_ratio_weighted_mean_raw": raw_weighted_mean,
        "timing": {"selector_eval_wall_s": float(t_eval),
                   "total_wall_s": float(time.time() - t0),
                   "batches": timer,
                   "n_envs_batch": int(E_batch),
                   "slots_per_s": float(len(slots) / max(t_eval, 1e-9))},
    }
    if step0_check:
        _skw = ({}
                if mode == "every_step"
                else {"cadence_rb": eff_rb, "cadence_node": eff_node})
        result["zero_init_step0_check"] = zero_init_rpq_equivalence(
            slots[0], None, rpq_ref=rpq_ref, modes=(mode,), E_batch=1,
            rb_trust_region=rb_trust_region, **_skw)
    return result


# ------------------------------------------------- zero-init RPQ equivalence
def zero_init_rpq_equivalence(slot, actor_policy=None, rpq_ref=None, modes=None,
                              E_batch=1, net_actor=None, arms=("full",),
                              cadence_rb=None, cadence_node=None,
                              rb_trust_region=False):
    """Assert a zero-init/deterministic actor reproduces RPQ exactly on a slot.

    actor_policy: optional callable; if None a fresh zero-init ShadowNetV2
    actor is created (or `net_actor` module used).  arms: knockout arms to
    test (full / rb_only / node_only -- at zero-init all are identical to RPQ).
    Compares deterministic eval SLA against the RPQ prediction-only reference
    (or the passed policy directly if rpq_ref is None).  Returns per-arm/mode
    diffs; raises on non-zero.
    """
    import torch
    from shadownet_v2 import ShadowNetV2ActorCritic
    modes = tuple(modes or ("cadence_matched", "every_step"))
    arms = tuple(arms or ("full",))
    if actor_policy is None:
        if net_actor is not None:
            actor = net_actor
        else:
            torch.manual_seed(0)
            actor = ShadowNetV2ActorCritic(init_gain=0.0).eval()
        actor_policy = TorchActorPolicy(actor)
    diffs = {}
    details = {}
    for arm in arms:
        for m in modes:
            _kw = {}
            if m != "every_step" and (cadence_rb is not None or cadence_node is not None):
                _kw = {"cadence_rb": cadence_rb, "cadence_node": cadence_node}
            pol = eval_slots([slot], policy=actor_policy, mode=arm, mode_cadence=m,
                             E_batch=E_batch, rb_trust_region=rb_trust_region, **_kw)
            key = slot["key"]
            if rpq_ref is not None and key in rpq_ref.get("per_slot", {}):
                rpq_sla = float(rpq_ref["per_slot"][key]["slaV3"])
                rpq_worst = float(rpq_ref["per_slot"][key]["worst_node_age_final"])
            else:
                rq = eval_slots([slot], policy=None, mode="rpq", mode_cadence="every_step",
                                E_batch=E_batch)
                rpq_sla = float(rq[key]["slaV3"])
                rpq_worst = float(rq[key]["worst_node_age_final"])
            d = float(pol[key]["slaV3"]) - rpq_sla
            dw = float(pol[key]["worst_node_age_final"]) - rpq_worst
            tag = m if arm == "full" else f"{arm}:{m}"
            diffs[tag] = d
            details[tag] = {"slot": key, "arm": arm, "mode": m,
                            "policy_slaV3": float(pol[key]["slaV3"]),
                            "rpq_slaV3": rpq_sla, "diff": d,
                            "worst_age_diff": dw}
            if d != 0.0 or dw != 0.0:
                raise AssertionError(
                    f"zero-init RPQ equivalence FAIL arm={arm} mode={m} slot={key}: "
                    f"policy={pol[key]['slaV3']} rpq={rpq_sla} diff={d} age_diff={dw}")
    return {"pass": True, "diffs": diffs, "details": details,
            "rb_trust_region": bool(rb_trust_region),
            "assertion": "diff == 0.0 for SLA_v3 and worst_node_age (all arms/modes)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="zero_init",
                    help="policy checkpoint .pt/.json; 'zero_init' = fresh zero-init actor")
    ap.add_argument("--mode", default="cadence_matched",
                    choices=["cadence_matched", "every_step"])
    ap.add_argument("--cadence-rb", type=int, default=0,
                    help="override M_rb for non-every_step modes (0=default 40; e.g. 131 for v22b)")
    ap.add_argument("--cadence-node", type=int, default=0,
                    help="override M_node for non-every_step modes (0=default 40; e.g. 64 for v22b)")
    ap.add_argument("--out", default="")
    ap.add_argument("--E-batch", type=int, default=E_BATCH_DEFAULT)
    ap.add_argument("--rpq-ref", default=str(RPQ_REF_PATH))
    ap.add_argument("--refresh-rpq", action="store_true")
    ap.add_argument("--step0-check", action="store_true")
    ap.add_argument("--rb-trust-region-finite-buffer", action="store_true",
                    help="V2.2c: state-dependent finite-buffer rb clip bounds")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    slots, slots_src = load_slots()
    policy, pol_info = load_policy(None if a.ckpt == "zero_init" else a.ckpt)
    rpq = get_rpq_reference(slots, cache_path=a.rpq_ref, refresh=a.refresh_rpq,
                            E_batch=a.E_batch, progress=not a.quiet)
    _cad_kw = {}
    if a.mode != "every_step":
        if int(a.cadence_rb) > 0:
            _cad_kw["cadence_rb"] = int(a.cadence_rb)
        if int(a.cadence_node) > 0:
            _cad_kw["cadence_node"] = int(a.cadence_node)
    if not a.quiet:
        print(f"[selector] slots={len(slots)} src={slots_src} ckpt={pol_info.get('format')} "
              f"mode={a.mode} cadence_override={_cad_kw or 'default'} rpq_source={rpq.get('source')} "
              f"rpq_calib_max_abs_diff={rpq['blueprint_calibration_max_abs_diff']:.3e}", flush=True)
    step0 = None
    if a.step0_check:
        step0 = zero_init_rpq_equivalence(
            slots[0], rpq_ref=rpq, modes=(a.mode,), E_batch=1,
            rb_trust_region=bool(a.rb_trust_region_finite_buffer), **_cad_kw)
        if not a.quiet:
            print(f"[selector] zero_init step0 check PASS diffs={step0['diffs']}", flush=True)
    res = evaluate_selector(policy, mode=a.mode, slots=slots, rpq_ref=rpq,
                            E_batch=a.E_batch, progress=not a.quiet,
                            step0_check=False,
                            rb_trust_region=bool(a.rb_trust_region_finite_buffer),
                            **_cad_kw)
    res["policy_info"] = pol_info
    if step0 is not None:
        res["zero_init_step0_check"] = step0
    res["cli_wall_s"] = float(time.time() - t0)
    print(f"[selector] cadence_rb={res['cadence_rb']} cadence_node={res['cadence_node']} "
          f"J_sel={res['J_sel']:.4f} CondA={res['CondA_sel']:.4f} "
          f"CondB={res['CondB_sel']:.4f} N32={res['N32_sel']:.4f} N6={res['N6_sel']:.4f} "
          f"guards_pass={res['guards_pass']} "
          f"(condA_ok={res['guards']['condA_ok']} margin={res['guards']['margins']['condA']:+.4f} "
          f"condB_ok={res['guards']['condB_ok']} margin={res['guards']['margins']['condB']:+.4f} "
          f"age_max_ok={res['guards']['age_max_ok']} floored_max={res['guards']['age']['ratio_max']:.4f} "
          f"margin={res['guards']['margins']['age_max']:+.4f} "
          f"age_mean_ok={res['guards']['age_mean_ok']} floored_wmean={res['guards']['age']['weighted_mean']:.4f} "
          f"margin={res['guards']['margins']['age_mean']:+.4f} "
          f"raw_max={res['guards']['age_raw']['raw_ratio_max']:.4f}) "
          f"wall={res['timing']['selector_eval_wall_s']:.1f}s", flush=True)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        print(f"[selector] wrote {out}", flush=True)
    else:
        print(json.dumps({k: res[k] for k in ("J_sel", "CondA_sel", "CondB_sel",
                                              "N32_sel", "N6_sel", "guards_pass",
                                              "condA_ok", "condB_ok", "age_max_ok",
                                              "age_mean_ok", "guard_thresholds",
                                              "guards", "status")}, indent=1))


if __name__ == "__main__":
    main()
