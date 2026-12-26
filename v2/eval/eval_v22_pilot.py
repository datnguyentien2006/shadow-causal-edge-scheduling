"""V2.2 Wave2 pilot evaluation on the Full-Val suites (Track A / Track B).

Track A: all 80 Full-Val Cond-A slots (4 suites x ep000-019: v35_val_N6_derated,
         v35_val_N6_faulty, v35_val_N32_derated, v35_val_N32_faulty).
Track B: all 80 Full-Val Cond-B slots + the synthetic Fixed Module D 4-phase
         stress probe (make_probe_v2, N in {6,24}, seeds 500+n).

Every arm (full | rb_only [dn=db=0] | node_only [mu_rb forced 0]) is evaluated
deterministically under BOTH deployment modes:
  cadence_matched (M_rb=40, M_node=40 residual hold)
  every_step      (M_rb=1,  M_node=1)
(6 evaluations per slot per track; batched by N class, E_batch=8).  Outputs
per-slot values, per-stratum and overall aggregates, pillars + ages, knockout
attribution tables, RPQ baseline (from v212_audit_m2a_m3 part1_per_slot) and
deltas, and static-rb reference values where available.

Anti-leakage: only v35_val_* suites + synthetic Module D probe.  Any path with
a locked split token (test/crossnode/ghent/iot_sensor/test_n32) is refused.

CLI:
  python v2/eval/eval_v22_pilot.py --track A --ckpt v2/checkpoints/v22_pilot_best.pt
  python v2/eval/eval_v22_pilot.py --track B --ckpt v2/checkpoints/v22_pilot_best.pt
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "v2/tests"):
    _sp = str(ROOT / _p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

import val_selector_v22 as VS  # noqa: E402

AUDIT_PATH = ROOT / "v2" / "reports" / "v212_audit_m2a_m3.json"
MODULE_D_PRIOR = ROOT / "v2" / "reports" / "v211_poc_524k_module_d.json"
T_P = 2400
PH = 600
PHASE_MACROS = PH // 5  # 120 macros/phase, 4 phases
SUITE_ORDER = ("v35_val_N6_derated", "v35_val_N6_faulty",
               "v35_val_N32_derated", "v35_val_N32_faulty")
DEFAULT_CKPT = ROOT / "v2" / "checkpoints" / "v22_pilot_best.pt"
PILLARS = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
           "pillar_plr_on", "pillar_undel", "pillar_plr_total")
POLICY_FIELDS = VS.RESULT_FLOAT_FIELDS
RPQ_FIELDS = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
              "pillar_plr_on", "pillar_undel", "pillar_plr_total")


# --------------------------------------------------------------------- slots
def load_val_slots(cond):
    """80 Full-Val slots for cond A or B from the v2.1.2 audit per-slot table."""
    assert cond in ("A", "B")
    audit = json.loads(AUDIT_PATH.read_text())
    per = audit["part1_per_slot"]
    rows = []
    for suite in SUITE_ORDER:
        assert suite.startswith(VS.ALLOWED_SUITE_PREFIX), f"non-Val suite {suite}"
        kind = "N32" if "N32" in suite else "N6"
        suf = "derated" if "derated" in suite else "faulty"
        for i in range(20):
            ep = f"ep{i:03d}"
            key = f"{ep}|{suite}|{cond}"
            assert key in per, f"missing audit slot {key}"
            v = per[key]
            assert v["cond"] == cond and v["suite"] == suite and v["ep"] == ep
            rows.append({
                "key": key, "suite": suite, "ep": ep, "cond": cond, "kind": kind,
                "stratum": f"{kind}_{suf}_Cond{cond}", "weight": 1.0 / 80.0,
                "rpq": v["rpq"], "static": v["static"],
            })
    assert len(rows) == 80
    audit_keys = {k for k, v in per.items() if v["cond"] == cond}
    assert audit_keys == {r["key"] for r in rows}, "audit Cond slots mismatch"
    return rows, audit


def rpq_ref_frame(slots):
    """Per-slot RPQ + static reference frame built from the audit table."""
    ref = {}
    for s in slots:
        r = s["rpq"]
        st = s["static"]
        best_rb = min(st, key=lambda k: float(st[k]["slaV3"]))
        ref[s["key"]] = {
            "slaV3": float(r["slaV3"]),
            "pillar_fresh": float(r["pillar_fresh"]),
            "pillar_back": float(r["pillar_back"]),
            "pillar_plr_off": float(r["pillar_plr_off"]),
            "pillar_plr_on": float(r["pillar_plr_on"]),
            "pillar_undel": float(r["pillar_undel"]),
            "pillar_plr_total": float(r["pillar_plr_off"]) + float(r["pillar_plr_on"]),
            "plr": float(r.get("plr", 0.0)),
            "static_rb0.0_slaV3": float(st["rb0.0"]["slaV3"]),
            "static_grid_best_slaV3": float(st[best_rb]["slaV3"]),
            "static_grid_best_rb": str(best_rb),
        }
    return ref


def _mean(vals):
    return float(np.mean(vals)) if vals else float("nan")


def agg_frame(slots, frame, fields):
    out = {"n": len(slots)}
    for f in fields:
        out[f] = _mean([float(frame[s["key"]][f]) for s in slots])
    for f in ("worst_node_age_final", "decision_rb_steps", "decision_node_steps"):
        if slots and f in frame[slots[0]["key"]]:
            if f == "worst_node_age_final":
                out["worst_node_age_max"] = float(max(frame[s["key"]][f] for s in slots))
            else:
                out[f] = float(np.mean([frame[s["key"]][f] for s in slots]))
    return out


def strata_of(slots):
    return sorted({s["stratum"] for s in slots})


def aggregate_all(slots, frame, fields):
    out = {"overall": agg_frame(slots, frame, fields), "by_stratum": {}}
    for st in strata_of(slots):
        out["by_stratum"][st] = agg_frame([s for s in slots if s["stratum"] == st],
                                          frame, fields)
    return out


def delta_frame(pol_frame, rpq_frame):
    """Per-slot delta vs RPQ (policy - rpq)."""
    d = {}
    for k, p in pol_frame.items():
        r = rpq_frame[k]
        d[k] = {"slaV3": float(p["slaV3"] - r["slaV3"])}
        for f in RPQ_FIELDS:
            if f in p and f in r:
                d[k][f] = float(p[f] - r[f])
    return d


def deltas_all(slots, pol_frame, rpq_frame):
    d = delta_frame(pol_frame, rpq_frame)
    out = {"overall": agg_frame(slots, d, RPQ_FIELDS), "by_stratum": {}}
    for st in strata_of(slots):
        out["by_stratum"][st] = agg_frame([s for s in slots if s["stratum"] == st],
                                          d, RPQ_FIELDS)
    return out


# --------------------------------------------------------------- checkpoint
def check_json_parity(pol, ckpt_path):
    """Cross-check exported sibling JSON actor against the loaded .pt actor."""
    js = Path(str(ckpt_path)).with_suffix(".json")
    if not js.exists() or not hasattr(pol, "actor"):
        return None
    import torch
    from json_codec import load_from_json
    ref, _meta = load_from_json(str(js))
    torch.manual_seed(5)
    dev = next(pol.actor.parameters()).device
    B, N = 2, 6
    g = torch.randn(B, 18, device=dev)
    x = torch.randn(B, N, 10, device=dev)
    mask = torch.ones(B, N, device=dev)
    h = torch.zeros(B, 32, device=dev)
    with torch.no_grad():
        out = pol.actor(g, x, mask, h)
    r = ref.forward(g.cpu().numpy(), x.cpu().numpy(), mask.cpu().numpy(), h.cpu().numpy())
    md = max(float(np.max(np.abs(out[k].cpu().numpy().astype(np.float64)
                                 - np.asarray(r[k], dtype=np.float64))))
             for k in ("delta_rb", "delta_n", "delta_b", "h"))
    return {"json": str(js), "max_abs_diff": md, "tolerance": 1e-5,
            "ok": bool(md < 1e-5)}


# ------------------------------------------------------- evaluation grid
def eval_track(track, slots, slots_all, rpq_frame, policy, arms, modes, E_batch,
               debug_limit=0, audit=None, cadence_by_mode=None,
               rb_trust_region=False):
    results = {m: {} for m in modes}
    timing = []
    cadence_by_mode = cadence_by_mode or {}
    for mode in modes:
        _cad = cadence_by_mode.get(mode, VS.MODE_CADENCE.get(mode))
        for arm in arms:
            t0 = time.time()
            t = []
            _kw = {}
            if _cad is not None:
                _kw = {"cadence_rb": _cad[0], "cadence_node": _cad[1]}
            per = VS.eval_slots(slots, policy=policy, mode=arm, mode_cadence=mode,
                                E_batch=E_batch, progress=False, timer=t,
                                rb_trust_region=bool(rb_trust_region), **_kw)
            wall = time.time() - t0
            timing.append({"mode": mode, "arm": arm, "n_slots": len(slots),
                           "cadence_rb": (_cad[0] if _cad else None),
                           "cadence_node": (_cad[1] if _cad else None),
                           "wall_s": float(wall), "batches": t})
            aggs = aggregate_all(slots, per, POLICY_FIELDS)
            per_slot = {k: {f: float(per[k][f]) for f in POLICY_FIELDS
                            if f in per[k]}
                        | {"decision_rb_steps": int(per[k]["decision_rb_steps"]),
                           "decision_node_steps": int(per[k]["decision_node_steps"]),
                           "conservation_err": float(per[k].get("conservation_err", 0.0))}
                        for k in per}
            results[mode][arm] = {"aggregates": aggs, "per_slot": per_slot,
                                  "wall_s": float(wall),
                                  "cadence_rb": (_cad[0] if _cad else None),
                                  "cadence_node": (_cad[1] if _cad else None)}
            deltas = deltas_all(slots, per_slot, rpq_frame)
            results[mode][arm]["deltas_vs_rpq"] = deltas
            print(f"[track{track}] mode={mode:16s} arm={arm:10s} n={len(slots)} "
                  f"wall={wall:.1f}s SLA={aggs['overall']['slaV3']:.4f} "
                  f"d_vs_rpq={deltas['overall']['slaV3']:+.4f} "
                  f"fresh={aggs['overall']['pillar_fresh']:.3f} "
                  f"back={aggs['overall']['pillar_back']:.3f} "
                  f"undel={aggs['overall']['pillar_undel']:.3f} "
                  f"plr_tot={aggs['overall']['pillar_plr_total']:.3f} "
                  f"mean_rb={aggs['overall']['mean_rb']:.4f} "
                  f"mu_rb={aggs['overall']['mean_mu_rb']:+.4f} "
                  f"P0={aggs['overall']['p_rb_eq0']:.3f} "
                  f"worst_age_max={aggs['overall']['worst_node_age_max']:.2f}",
                  flush=True)
    # knockout attribution tables
    knockout = {}
    for mode in modes:
        def _tbl(sub_slots, key):
            full = results[mode]["full"]["aggregates"][key]
            rb = results[mode]["rb_only"]["aggregates"][key] if "rb_only" in results[mode] else None
            node = results[mode]["node_only"]["aggregates"][key] if "node_only" in results[mode] else None
            return {
                "full_sla": full["slaV3"],
                "rb_only_sla": rb["slaV3"] if rb else None,
                "node_only_sla": node["slaV3"] if node else None,
                "rb_head_removed_delta": (rb["slaV3"] - full["slaV3"]) if rb else None,
                "node_head_removed_delta": (node["slaV3"] - full["slaV3"]) if node else None,
            }
        tbl = {"overall": _tbl(slots, "overall"), "by_stratum": {}}
        for st in strata_of(slots):
            sub = [s for s in slots if s["stratum"] == st]
            full = results[mode]["full"]["aggregates"]["by_stratum"][st]
            rb = (results[mode]["rb_only"]["aggregates"]["by_stratum"][st]
                  if "rb_only" in results[mode] else None)
            node = (results[mode]["node_only"]["aggregates"]["by_stratum"][st]
                    if "node_only" in results[mode] else None)
            tbl["by_stratum"][st] = {
                "n": len(sub), "full_sla": full["slaV3"],
                "rb_only_sla": rb["slaV3"] if rb else None,
                "node_only_sla": node["slaV3"] if node else None,
                "rb_head_removed_delta": (rb["slaV3"] - full["slaV3"]) if rb else None,
                "node_head_removed_delta": (node["slaV3"] - full["slaV3"]) if node else None,
            }
        knockout[mode] = tbl
    return results, timing, knockout


def arm_invariant_checks(results, arms, modes, slots):
    """Structural assertions on knockout semantics (rb_only has zero node
    residual; node_only has zero rb residual)."""
    checks = {}
    ok = True
    for mode in modes:
        for arm in arms:
            ps = results[mode][arm]["per_slot"]
            if arm == "node_only":
                mx = max(abs(float(ps[s["key"]]["mean_mu_rb"])) for s in slots)
                ok = ok and (mx == 0.0)
                checks[f"{mode}|node_only|max_abs_mean_mu_rb"] = float(mx)
            elif arm == "rb_only":
                mx_dn = max(abs(float(ps[s["key"]]["std_dn"])) for s in slots)
                mx_abs = max(abs(float(ps[s["key"]]["mean_abs_dn"])) for s in slots)
                ok = ok and (mx_dn == 0.0 and mx_abs == 0.0)
                checks[f"{mode}|rb_only|max_std_dn"] = float(mx_dn)
                checks[f"{mode}|rb_only|max_mean_abs_dn"] = float(mx_abs)
    checks["pass"] = bool(ok)
    return checks


# ------------------------------------------------------------ module D (Track B)
def module_d_eval(policy, arms, modes, progress=True, cadence_by_mode=None,
                  rb_trust_region=False):
    import run_module_d_v21 as MD  # v2/tests
    cadence_by_mode = cadence_by_mode or {}
    prior = {}
    if MODULE_D_PRIOR.exists():
        doc = json.loads(MODULE_D_PRIOR.read_text())
        for pname, pv in doc.get("policies", {}).items():
            if isinstance(pv, dict):
                tot = {k: (v.get("total_slaV3") if isinstance(v, dict) else None)
                       for k, v in pv.items() if isinstance(v, dict)}
                if tot:
                    prior[pname] = tot
    out = {
        "params": {"T_P": T_P, "PH": PH, "PHASE_MACROS": PHASE_MACROS,
                   "CAP_TOT": float(MD.CAP_TOT), "BACK_FRAC": float(MD.BACK_FRAC),
                   "BETA_P3": float(MD.BETA_P3), "probe_seeds": {"N6": 506, "N24": 524},
                   "probe_source": "run_module_d_v21.make_probe_v2 (reused verbatim)"},
        "prior_baselines_v211_poc_524k_module_d": prior,
        "rpq": {},
        "results": {m: {a: {} for a in arms} for m in modes},
        "deltas_vs_rpq": {m: {a: {} for a in arms} for m in modes},
    }
    def _summary(res):
        e0 = res["per_env"][0]
        phases = []
        for pr in (res.get("phase_records") or []):
            pe = dict(pr["env0"])
            pe["phase"] = int(pr["phase"])
            pe["macro_end"] = int(pr["macro_end"])
            phases.append(pe)
        return {"total_slaV3": float(e0["slaV3"]),
                "pillar_fresh": float(e0["pillar_fresh"]),
                "pillar_back": float(e0["pillar_back"]),
                "pillar_undel": float(e0["pillar_undel"]),
                "pillar_plr_off": float(e0["pillar_plr_off"]),
                "pillar_plr_on": float(e0["pillar_plr_on"]),
                "mean_rb": float(e0["mean_rb"]),
                "mean_mu_rb": float(e0["mean_mu_rb"]),
                "p_rb_eq0": float(e0["p_rb_eq0"]),
                "std_dn": float(e0["std_dn"]),
                "worst_node_age_final": float(e0["worst_node_age_final"]),
                "mean_node_age_final": float(e0["mean_node_age_final"]),
                "phases": phases}
    for n, seed in ((6, 506), (24, 524)):
        batch = MD.make_probe_v2(n, seed)
        rq = _summary(VS.eval_episode_arrays(batch, policy=None, mode="rpq",
                                             mode_cadence="every_step",
                                             ticks=T_P, phase_macros=PHASE_MACROS,
                                             rb_trust_region=False))
        out["rpq"][f"N{n}"] = rq
        for mode in modes:
            _cad = cadence_by_mode.get(mode, VS.MODE_CADENCE.get(mode))
            _kw = ({"cadence_rb": _cad[0], "cadence_node": _cad[1]}
                   if _cad is not None else {})
            for arm in arms:
                res = VS.eval_episode_arrays(
                    batch, policy=policy, mode=arm, mode_cadence=mode, ticks=T_P,
                    phase_macros=PHASE_MACROS,
                    rb_trust_region=bool(rb_trust_region), **_kw)
                sm = _summary(res)
                out["results"][mode][arm][f"N{n}"] = sm
                dph = []
                for p, rp in zip(sm["phases"], rq["phases"]):
                    d = {"phase": p["phase"],
                         "slaV3_cum_delta": p["slaV3_cum"] - rp["slaV3_cum"],
                         "slaV3_phase_delta": p["slaV3_phase"] - rp["slaV3_phase"],
                         "plr_cum_delta": p["plr_cum"] - rp["plr_cum"],
                         "pillar_undel_cum_delta": p["pillar_undel_cum"] - rp["pillar_undel_cum"]}
                    dph.append(d)
                out["deltas_vs_rpq"][mode][arm][f"N{n}"] = {
                    "total_slaV3_delta": sm["total_slaV3"] - rq["total_slaV3"],
                    "phases": dph}
                if progress:
                    print(f"[module_d] N{n} mode={mode:16s} arm={arm:10s} "
                          f"total_SLA={sm['total_slaV3']:.4f} "
                          f"(RPQ={rq['total_slaV3']:.4f} d={sm['total_slaV3']-rq['total_slaV3']:+.4f}) "
                          "phases[RB/PLR/undel/SLA]: "
                          + " | ".join(f"P{p['phase']}:{p['mean_rb_phase']:.3f}/"
                                       f"{p['plr_cum']:.3f}/{p['pillar_undel_cum']:.2f}/"
                                       f"{p['slaV3_cum']:.2f}"
                                       for p in sm["phases"]), flush=True)
    # cross-check computed RPQ vs prior rule_proactive baselines (if present)
    xc = {}
    if "rule_proactive" in prior:
        for n, key in ((6, "N6"), (24, "N24")):
            pv = prior["rule_proactive"].get(key)
            cv = out["rpq"][f"N{n}"]["total_slaV3"]
            if pv is not None:
                xc[f"N{n}"] = {"computed_rpq": cv, "prior_rule_proactive": float(pv),
                               "abs_diff": abs(cv - float(pv))}
    out["rpq_crosscheck_vs_prior_rule_proactive"] = xc
    out["overall_N6_N24"] = {
        "note": "Module D has two node counts N6 and N24; overall = mean of the two totals.",
        "rpq_total_mean": float(np.mean([out["rpq"]["N6"]["total_slaV3"],
                                         out["rpq"]["N24"]["total_slaV3"]])),
        "results_total_mean": {
            m: {a: float(np.mean([out["results"][m][a]["N6"]["total_slaV3"],
                                  out["results"][m][a]["N24"]["total_slaV3"]]))
                for a in arms} for m in modes},
    }
    return out


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, choices=["A", "B"])
    ap.add_argument("--version", default="v22", choices=["v22", "v22b", "v22c"],
                    help="v22b: default cadence_matched M_rb=131/M_node=64; "
                         "v22c: default cadence_matched M_rb=64/M_node=64")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--out", default="")
    ap.add_argument("--arms", default="full,rb_only,node_only")
    ap.add_argument("--modes", default="cadence_matched,every_step")
    ap.add_argument("--every-step-eval", action="store_true",
                    help="ensure every_step is included in modes")
    ap.add_argument("--no-every-step", action="store_true",
                    help="evaluate cadence_matched only")
    ap.add_argument("--E-batch", type=int, default=8)
    ap.add_argument("--cadence-rb", type=int, default=0,
                    help="M_rb for non-every_step modes (0=auto: v22 40, v22b 131, "
                         "v22c 64; every_step stays 1)")
    ap.add_argument("--cadence-node", type=int, default=0,
                    help="M_node for non-every_step modes (0=auto: v22 40, v22b 64, "
                         "v22c 64; every_step stays 1)")
    ap.add_argument("--rb-trust-region-finite-buffer", action="store_true",
                    help="V2.2c: state-dependent finite-buffer rb clip bounds in eval")
    ap.add_argument("--debug-limit", type=int, default=0,
                    help="DEBUG only: evaluate first N slots (status PARTIAL_DEBUG_LIMIT)")
    ap.add_argument("--skip-module-d", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    track = a.track
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for arm in arms:
        assert arm in ("full", "rb_only", "node_only"), f"bad arm {arm!r}"
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    if a.every_step_eval and "every_step" not in modes:
        modes.append("every_step")
    if a.no_every_step:
        modes = [m for m in modes if m != "every_step"]
    for m in modes:
        assert m in VS.MODE_CADENCE, f"bad mode {m!r}"
    if "full" not in arms:
        arms = ["full"] + arms  # knockout tables need full

    # Resolve per-mode cadence: every_step stays (1,1); other modes
    # (cadence_matched) use --cadence-rb/--cadence-node or version default.
    version = str(a.version)
    rb_trust_region = bool(a.rb_trust_region_finite_buffer)
    _base_rb = (131 if version == "v22b"
                else (64 if version == "v22c"
                      else VS.MODE_CADENCE["cadence_matched"][0]))
    _base_nd = (64 if version == "v22b"
                else (64 if version == "v22c"
                      else VS.MODE_CADENCE["cadence_matched"][1]))
    _cad_rb = int(a.cadence_rb) if int(a.cadence_rb) > 0 else int(_base_rb)
    _cad_nd = int(a.cadence_node) if int(a.cadence_node) > 0 else int(_base_nd)
    cadence_by_mode = {m: ((1, 1) if m == "every_step" else (_cad_rb, _cad_nd))
                       for m in modes}
    print(f"[track{track}] version={version} cadence_by_mode={cadence_by_mode} "
          f"rb_trust_region={rb_trust_region}", flush=True)

    cond = track
    slots_all, audit = load_val_slots(cond)
    slots = slots_all[:int(a.debug_limit)] if a.debug_limit > 0 else slots_all
    rpq_frame_all = rpq_ref_frame(slots_all)
    rpq_frame = {s["key"]: rpq_frame_all[s["key"]] for s in slots}

    if a.out:
        out_path = Path(a.out)
    elif a.debug_limit > 0:
        out_path = ROOT / "v2" / "checkpoints" / (
            f"{version}_eval_debug_track{track}.json")
    else:
        out_path = ROOT / "v2" / "reports" / f"{version}_eval_track{track}.json"

    policy, pol_info = VS.load_policy(a.ckpt)
    parity = check_json_parity(policy, a.ckpt)
    print(f"[track{track}] ckpt={a.ckpt} format={pol_info.get('format')} "
          f"update={pol_info.get('update')} n_slots={len(slots)}/{len(slots_all)} "
          f"arms={arms} modes={modes} E_batch={a.E_batch} "
          f"json_parity={(parity['max_abs_diff'] if parity else None)}", flush=True)
    if parity is not None:
        assert parity["ok"], f"checkpoint .pt vs sibling .json parity FAIL: {parity}"

    # Deterministic zero-init RPQ equivalence (separate check, all arms x modes).
    slot0 = slots_all[0]
    rq0 = VS.eval_slots([slot0], policy=None, mode="rpq", mode_cadence="every_step",
                        E_batch=1)
    rpq_mini = {"per_slot": rq0}
    step0 = VS.zero_init_rpq_equivalence(slot0, actor_policy=None, rpq_ref=rpq_mini,
                                         modes=tuple(modes), arms=tuple(arms),
                                         E_batch=1, rb_trust_region=rb_trust_region)
    step0["slot_key"] = slot0["key"]
    print(f"[track{track}] zero-init RPQ equivalence PASS slot={slot0['key']} "
          f"diffs={step0['diffs']}", flush=True)

    results, timing, knockout = eval_track(track, slots, slots_all, rpq_frame,
                                           policy, arms, modes, a.E_batch,
                                           debug_limit=a.debug_limit, audit=audit,
                                           cadence_by_mode=cadence_by_mode,
                                           rb_trust_region=rb_trust_region)
    invariants = arm_invariant_checks(results, arms, modes, slots)
    assert invariants["pass"], f"arm invariant FAIL: {invariants}"

    # RPQ / static reference aggregates over evaluated slots + audit cross-check
    rpq_aggs = aggregate_all(slots, rpq_frame, RPQ_FIELDS + ("static_rb0.0_slaV3", "static_grid_best_slaV3"))
    audit_pub = {}
    if audit is not None:
        pa = audit.get("part1_aggregates", {})
        keys = {"A": ["CondA80"] + [f"{k}_{suf}_CondA" for k in ("N6", "N32")
                                    for suf in ("derated", "faulty")],
                "B": ["CondB80"] + [f"{k}_{suf}_CondB" for k in ("N6", "N32")
                                    for suf in ("derated", "faulty")]}[track]
        for k in keys:
            if k in pa:
                audit_pub[k] = {"n": pa[k].get("n"), "rpq": pa[k].get("rpq"),
                                "oracle": pa[k].get("oracle"),
                                "headroom_pts": pa[k].get("headroom_pts")}
    rpq_crosscheck = {}
    if not a.debug_limit:
        if track == "A" and "CondA80" in audit_pub:
            rpq_crosscheck["overall_vs_audit_CondA80"] = (
                rpq_aggs["overall"]["slaV3"] - float(audit_pub["CondA80"]["rpq"]["slaV3"]))
        if track == "B" and "CondB80" in audit_pub:
            rpq_crosscheck["overall_vs_audit_CondB80"] = (
                rpq_aggs["overall"]["slaV3"] - float(audit_pub["CondB80"]["rpq"]["slaV3"]))
        for st in strata_of(slots):
            if st in audit_pub and audit_pub[st].get("rpq"):
                rpq_crosscheck[f"{st}_vs_audit"] = (
                    rpq_aggs["by_stratum"][st]["slaV3"] - float(audit_pub[st]["rpq"]["slaV3"]))
    else:
        rpq_crosscheck["note"] = ("debug_limit active: audit aggregate crosscheck skipped "
                                  "(partial slot set)")

    nan_fields = 0
    for mode in modes:
        for arm in arms:
            for s in slots:
                v = results[mode][arm]["per_slot"][s["key"]]
                for f in POLICY_FIELDS:
                    if not np.isfinite(float(v[f])):
                        nan_fields += 1

    module_d = None
    if track == "B" and not a.skip_module_d:
        t_md = time.time()
        module_d = module_d_eval(policy, arms, modes, progress=True,
                                 cadence_by_mode=cadence_by_mode,
                                 rb_trust_region=rb_trust_region)
        module_d["wall_s"] = float(time.time() - t_md)
        module_d["cadence_by_mode"] = {m: list(c) for m, c in cadence_by_mode.items()}

    status = "COMPLETE" if (a.debug_limit <= 0 and nan_fields == 0) else (
        "PARTIAL_DEBUG_LIMIT" if a.debug_limit > 0 else "FAIL_NAN")
    if nan_fields > 0:
        status = "FAIL_NAN"
    wall_s = float(time.time() - t0)
    _ver_title = {"v22": "V2.2 Wave2", "v22b": "V2.2b", "v22c": "V2.2c"}.get(
        version, version)
    report = {
        "title": f"{_ver_title} pilot evaluation - Track {track} "
                 f"({len(slots)} Full-Val Cond-{cond} slots"
                 + (" + Module D stress probe" if module_d is not None else "") + ")",
        "module": "eval_v22_pilot",
        "version": version,
        "track": track,
        "cond": cond,
        "ckpt": str(a.ckpt),
        "ckpt_info": pol_info,
        "ckpt_json_parity": parity,
        "config": {
            "version": version,
            "n_slots": len(slots), "n_slots_available": len(slots_all),
            "debug_limit": int(a.debug_limit),
            "arms": arms, "modes": modes,
            "cadence_by_mode": {m: {"M_rb": cadence_by_mode[m][0],
                                    "M_node": cadence_by_mode[m][1]} for m in modes},
            "cadence_rb_requested": int(a.cadence_rb),
            "cadence_node_requested": int(a.cadence_node),
            "cadence_note": ("every_step fixed at M_rb=1/M_node=1; non-every_step modes "
                             "use --cadence-rb/--cadence-node (0=auto: v22 40/40, "
                             "v22b 131/64, v22c 64/64)"),
            "rb_trust_region_finite_buffer": bool(rb_trust_region),
            "cadence": {m: {"M_rb": cadence_by_mode[m][0],
                            "M_node": cadence_by_mode[m][1]} for m in modes},
            "E_batch": int(a.E_batch),
            "objective": "lower SLA_v3 is better; deltas are policy - RPQ (negative = better)",
            "rpq_source": "v2/reports/v212_audit_m2a_m3.json part1_per_slot (exact engine values)",
        },
        "step0_zero_init_check": step0,
        "arm_invariant_checks": invariants,
        "rpq_baseline": {
            "frame_note": ("RPQ per-slot values from the audit (SLA + pillars; audit has no "
                           "node-age columns). static_rb0.0 and static_grid_best are from the "
                           "audit static 8-point rb grid; static_grid_best is per-slot best, "
                           "not a deployable global constant."),
            "aggregates_on_evaluated_slots": rpq_aggs,
            "audit_published_aggregates": audit_pub,
            "crosscheck_vs_audit": rpq_crosscheck,
            "full160_constants": {"CondA": VS.FULL160_RPQ_A, "CondB": VS.FULL160_RPQ_B},
            "static_oracle_ceiling_note": (
                "Published static oracle ceiling: +1.665 pts above RPQ on the full 160 "
                "(v212 audit); static_grid_best per-slot aggregate is a per-slot oracle, "
                "not achievable by a single static rb."),
        },
        "results": results,
        "knockout_attribution": knockout,
        "module_d": module_d,
        "status": status,
        "n_nan_fields": int(nan_fields),
        "wall_s": wall_s,
        "wall_time_s": wall_s,
        "timing": {"evaluations": timing,
                   "mean_wall_per_eval_s": float(np.mean([x["wall_s"] for x in timing]))
                   if timing else 0.0},
        "honesty": {
            "notes": [
                "All 6 (mode x arm) evaluations per slot run deterministic batch det-eval "
                "through the exact unified kernel; no stochastic sampling.",
                "rpq baseline values are audit per-slot values (not recomputed here; the "
                "zero-init equivalence check recomputes RPQ on slot 0 and asserts diff==0.0).",
                "No locked split path is accessed: only v35_val_* suites and the synthetic "
                "Module D probe; every slot path is re-asserted by val_selector_v22.",
            ],
            "verified_output_path": str(out_path),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(out_path)
    print(f"[track{track}] status={status} n_nan={nan_fields} "
          f"wall={report['wall_time_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
