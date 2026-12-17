"""C2-fixed / DPP-C2 / Tuned-C2 baseline search + evaluation (Phase 4-Train-B).

Modes (exactly one per invocation):
  --search [--stage1-only] [--limit-candidates N]
      Fixed-C2 static (rb, bo, ba) ParamEdgePolicy grid search on the
      VAL_SUBSET-style 8 val episodes (v35_val_N6/N32 x derated/faulty x
      ep000-001) x conditions A/B (16 rollouts/candidate), score
      0.4*meanA + 0.6*meanB of SLA_v3.  Stage 1: rb{0.3,0.5,0.7} x
      bo{0,0.5,1.0} x ba{0,0.5} (18).  Stage 2: refine around the best
      (rb+-0.1, bo+-0.25, ba+-0.25, clipped [0,1], unique, <=12 more).
      Writes results/rl/fixedc2_search.json + ranked table.
  --eval-fixed RB BO BA
      Full suite (4 groups x 20 eps x A/B = 160 rollouts) ->
      results/rl/v35_c2baselines_fixed.csv
  --eval-dpp-c2 BO BA
      DppC2Policy: per-tick rb_t = DPP-buf share s(t) exactly as
      eval_p4diag.DppBufPolicy pressure logic (copy below), allocation
      delegated to ParamEdgePolicy(rb_t, BO, BA).
      -> results/rl/v35_c2baselines_dpp.csv
  --eval-tuned-c2 BO BA
      TunedC2Policy: rb(t) mirrored exactly from
      eval_p4prep.TunedHeuristicPolicy.allocate (rho_hat via w1 arrivals,
      oldest-back-age, tot_back branches; BOTH-drain branches preserved
      verbatim, reserve branches delegate to ParamEdgePolicy(rb_t, BO, BA)).
      -> results/rl/v35_c2baselines_tuned.csv

All eval modes: fresh TwinSim per rollout, metrics via sim.metrics() +
pillars copied from eval_sweep.pillars, regimes via
eval_p4prep.stratified_metrics with outages parsed from outages.csv
(eval_sweep pattern), incremental CSV (flush per row, resume skips
completed (episode, condition) keys).  --limit-eps N caps episodes/group.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "env"))
from backfill_twin import TwinSim, ParamEdgePolicy, drain_oldest_global  # noqa: E402
import eval_p4prep as P35  # noqa: E402  (COND_B, GROUPS, stratified_metrics)

TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
COND_B = P35.COND_B
GROUPS = P35.GROUPS
VAL_SUBSET_GROUPS = ["v35_val_N6_derated", "v35_val_N6_faulty",
                     "v35_val_N32_derated", "v35_val_N32_faulty"]


def pillars(m):
    # Copied from eval_sweep.pillars (same definitions/keys).
    back_del = m['delivBack'] / max(1, m['genBack'])
    fresh = m['newDelayMean'] / 0.5 + m.get('newDelayP95', 0.0) / 2.0 + 25.0 * m.get('freshSloMissRate', 0.0)
    back = m['backDelayMean'] / 30.0 + m.get('backDelayP95', 0.0) / 60.0 + m.get('drainMean', 0.0) / 30.0
    return {
        'freshPillar': fresh, 'backPillar': back,
        'plrOfflinePillar': 150.0 * m.get('plrOffline', 0.0),
        'plrOnlinePillar': 150.0 * m.get('plrOnline', 0.0),
        'undeliveredPillar': 50.0 * (1.0 - back_del),
        'backDelivered': back_del,
    }


class DppC2Policy:
    """DPP-buf share s(t) (eval_p4diag.DppBufPolicy.allocate pressure logic
    copied verbatim: sqn/sqb + log1p ages + 5*max_occ back/cap via v.sim,
    C=1200, clip [0.05, 1]) used as rb_t, allocation delegated to
    ParamEdgePolicy(rb_t, BO, BA)."""
    key = "dpp_c2"

    def __init__(self, beta_occ, beta_age):
        self.beta_occ = float(beta_occ)
        self.beta_age = float(beta_age)
        self._pe = ParamEdgePolicy(0.5, self.beta_occ, self.beta_age)

    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            self._pe.allocate(now, tokens, views, sink, ctx)
            return
        sqn = sqb = 0; age_n = age_b = 0.0; max_occ = 0.0
        for v in views:
            if not v.connected():
                continue
            sqn += v.newCount(); sqb += v.backCount()
            tn = v.newHeadGenTime(); tb = v.backHeadGenTime()
            if tn is not None: age_n = max(age_n, now - tn)
            if tb is not None: age_b = max(age_b, now - tb)
            cap = getattr(getattr(v, "sim", None), "edge_buffer_capacity", 0) or 0
            if cap and cap > 0:
                max_occ = max(max_occ, v.backCount() / float(cap))
        C = 1200.0
        p_new = sqn / C + np.log1p(age_n)
        p_back = sqb / C + np.log1p(age_b) + 5.0 * max_occ
        s = float(np.clip(p_back / (p_back + p_new + 1e-9), 0.05, 1.0)) if (p_back + p_new) > 0 else 0.05
        self._pe.rb = float(s)
        self._pe.allocate(now, tokens, views, sink, ctx)


class TunedC2Policy:
    """rb(t) mirrored exactly from eval_p4prep.TunedHeuristicPolicy.allocate:
    w1 = max(1, int(round(1/dt))); arr = w1-window arrivals over views;
    rho_hat = arr/max(1, w1*tok); oldest_back/tot_back over connected views;
    tot_back==0 -> drain BOTH; oldest_back > 45 -> drain BOTH;
    rho_hat>=0.95 -> frac 0.25; >=0.7 -> 0.50; else 0.75 (reserve quota
    min(floor(frac*tok+0.5), tok) in the original).  Here the BOTH branches
    are preserved verbatim and the reserve branches delegate allocation to
    ParamEdgePolicy(rb_t=frac, BO, BA) with the same frac."""
    key = "tuned_c2"

    def __init__(self, beta_occ, beta_age, rho_lo=0.7, rho_hi=0.95, back_age_hi=45.0):
        self.rho_lo = rho_lo; self.rho_hi = rho_hi; self.back_age_hi = back_age_hi
        self.beta_occ = float(beta_occ); self.beta_age = float(beta_age)
        self._pe = ParamEdgePolicy(0.5, self.beta_occ, self.beta_age)

    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        w1 = max(1, int(round(1.0 / ctx["dt"])))
        arr = sum(v.recentArrivalsNew(w1) + v.recentArrivalsBack(w1) for v in views)
        rho_hat = arr / max(1.0, w1 * tok)
        oldest_back = 0.0; tot_back = 0
        for v in views:
            if v.connected():
                tot_back += v.backCount()
                tb = v.backHeadGenTime()
                if tb is not None: oldest_back = max(oldest_back, now - tb)
        if tot_back == 0:
            drain_oldest_global(views, sink, tok, "BOTH"); return
        if oldest_back > self.back_age_hi:
            drain_oldest_global(views, sink, tok, "BOTH"); return
        if rho_hat >= self.rho_hi:
            frac = 0.25
        elif rho_hat >= self.rho_lo:
            frac = 0.50
        else:
            frac = 0.75
        self._pe.rb = float(frac)
        self._pe.allocate(now, tokens, views, sink, ctx)


def _val_subset_eps():
    eps = []
    for g in VAL_SUBSET_GROUPS:
        for i in (0, 1):
            eps.append(str(TRACES / g / f"ep{i:03d}"))
    return eps


def _score_candidate(rb, bo, ba, eps_dirs):
    means = {}
    for cond_name, kw in (("A", {}), ("B", COND_B)):
        vals = []
        for ep in eps_dirs:
            sim = TwinSim(ep, **kw)
            m = sim.run_to_end(ParamEdgePolicy(rb, bo, ba))
            vals.append(float(m["slaV3"]))
        means[cond_name] = float(np.mean(vals)) if vals else float("inf")
    return 0.4 * means["A"] + 0.6 * means["B"], means["A"], means["B"]


def _clip01(x):
    return min(1.0, max(0.0, float(x)))


def run_search(stage1_only, limit_candidates):
    OUT.mkdir(parents=True, exist_ok=True)
    eps_dirs = _val_subset_eps()
    stage1 = [(rb, bo, ba) for rb in (0.3, 0.5, 0.7) for bo in (0.0, 0.5, 1.0) for ba in (0.0, 0.5)]
    if limit_candidates is not None:
        stage1 = stage1[:int(limit_candidates)]
    results1 = []
    seen = set()
    for rb, bo, ba in stage1:
        score, ma, mb = _score_candidate(rb, bo, ba, eps_dirs)
        rec = {"rb": rb, "beta_occ": bo, "beta_age": ba, "meanA": ma, "meanB": mb, "score": score}
        results1.append(rec)
        seen.add((round(rb, 6), round(bo, 6), round(ba, 6)))
        print(f"[search] stage1 rb={rb} bo={bo} ba={ba} meanA={ma:.4f} meanB={mb:.4f} score={score:.4f}", flush=True)
    best = min(results1, key=lambda r: r["score"]) if results1 else None
    results2 = []
    if not stage1_only and best is not None:
        offsets = [(0.1, 0, 0), (-0.1, 0, 0), (0, 0.25, 0), (0, -0.25, 0), (0, 0, 0.25), (0, 0, -0.25),
                   (0.1, 0.25, 0), (0.1, -0.25, 0), (-0.1, 0.25, 0), (-0.1, -0.25, 0),
                   (0.1, 0, 0.25), (0.1, 0, -0.25), (-0.1, 0, 0.25), (-0.1, 0, -0.25),
                   (0, 0.25, 0.25), (0, 0.25, -0.25), (0, -0.25, 0.25), (0, -0.25, -0.25)]
        cand2 = []
        for drb, dbo, dba in offsets:
            c = (_clip01(best["rb"] + drb), _clip01(best["beta_occ"] + dbo), _clip01(best["beta_age"] + dba))
            key = (round(c[0], 6), round(c[1], 6), round(c[2], 6))
            if key in seen:
                continue
            seen.add(key)
            cand2.append(c)
            if len(cand2) >= 12:
                break
        for rb, bo, ba in cand2:
            score, ma, mb = _score_candidate(rb, bo, ba, eps_dirs)
            rec = {"rb": rb, "beta_occ": bo, "beta_age": ba, "meanA": ma, "meanB": mb, "score": score}
            results2.append(rec)
            print(f"[search] stage2 rb={rb} bo={bo} ba={ba} meanA={ma:.4f} meanB={mb:.4f} score={score:.4f}", flush=True)
    all_res = results1 + results2
    all_res_sorted = sorted(all_res, key=lambda r: r["score"])
    print("[search] ranked (best first):", flush=True)
    for i, r in enumerate(all_res_sorted):
        print(f"  #{i+1} rb={r['rb']} bo={r['beta_occ']} ba={r['beta_age']} "
              f"meanA={r['meanA']:.4f} meanB={r['meanB']:.4f} score={r['score']:.4f}", flush=True)
    doc = {"score_weights": {"A": 0.4, "B": 0.6}, "eps": eps_dirs,
           "cond_b": COND_B, "stage1": results1, "stage2": results2,
           "best": all_res_sorted[0] if all_res_sorted else None}
    out_path = OUT / "fixedc2_search.json"
    out_path.write_text(json.dumps(doc, indent=2))
    print("wrote", out_path, flush=True)
    return doc


def _outages_for(ep_dir):
    obe = {}
    with open(Path(ep_dir) / "outages.csv", newline="") as f:
        for r in csv.DictReader(f):
            obe.setdefault(int(r["edge_id"]), []).append(
                (int(r["t_start_tick"]) * 0.1, int(r["t_end_tick"]) * 0.1))
    return obe


def run_eval(label, rb_disp, bo, ba, policy_factory, out_name, limit_eps):
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / out_name
    done_keys = set()
    fields = None
    if out_path.exists():
        with open(out_path, newline="") as _f:
            _rd = csv.DictReader(_f); fields = _rd.fieldnames
            for _r in _rd:
                done_keys.add((_r["episode"], _r["condition"]))
        out_f = open(out_path, "a", newline="")
        writer = csv.DictWriter(out_f, fieldnames=list(fields))
        print(f"[c2eval] resume {out_path.name}: {len(done_keys)} rows done", flush=True)
    else:
        out_f = open(out_path, "w", newline="")
        writer = None
    n_written = 0
    try:
        for group in GROUPS:
            eps = sorted(str(p) for p in (TRACES / group).glob("ep*") if p.is_dir())
            if limit_eps is not None:
                eps = eps[:int(limit_eps)]
            for ep in eps:
                obe = _outages_for(ep)
                for cond, kw in (("A", {}), ("B", COND_B)):
                    ep_key = group + "/" + Path(ep).name
                    if (ep_key, cond) in done_keys:
                        continue
                    sim = TwinSim(ep, **kw)
                    m = sim.run_to_end(policy_factory())
                    pil = pillars(m)
                    regm = P35.stratified_metrics(sim, obe)
                    row = {"label": label, "rb": rb_disp, "beta_occ": bo, "beta_age": ba,
                           "group": group, "episode": ep_key, "condition": cond,
                           "slaV3": m.get("slaV3"), "slaV3Controllable": m.get("slaV3Controllable"),
                           "freshPillar": pil["freshPillar"], "backPillar": pil["backPillar"],
                           "plrOfflinePillar": pil["plrOfflinePillar"], "plrOnlinePillar": pil["plrOnlinePillar"],
                           "undeliveredPillar": pil["undeliveredPillar"],
                           "newDelayMean": m["newDelayMean"], "newDelayP95": m.get("newDelayP95"),
                           "backDelayMean": m["backDelayMean"], "backDelayP95": m.get("backDelayP95"),
                           "drainMean": m.get("drainMean"), "backlogPeak": m["backlogPeak"],
                           "freshSloMissRate": m.get("freshSloMissRate"),
                           "plr": m.get("plr", 0.0), "plrOffline": m.get("plrOffline", 0.0),
                           "plrOnline": m.get("plrOnline", 0.0),
                           "goodput": m.get("goodput", 0.0), "backDelivered": pil["backDelivered"],
                           "regimes": json.dumps(regm)}
                    if writer is None:
                        writer = csv.DictWriter(out_f, fieldnames=list(row.keys())); writer.writeheader()
                    writer.writerow(row); out_f.flush()
                    n_written += 1
                    print(f"[c2eval:{label}] {ep_key} cond={cond} slaV3={row['slaV3']:.4f}", flush=True)
    finally:
        out_f.close()
    print("wrote", out_path, "new_rows", n_written, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--limit-candidates", type=int, default=None)
    ap.add_argument("--eval-fixed", nargs=3, type=float, metavar=("RB", "BO", "BA"), default=None)
    ap.add_argument("--eval-dpp-c2", nargs=2, type=float, metavar=("BO", "BA"), default=None)
    ap.add_argument("--eval-tuned-c2", nargs=2, type=float, metavar=("BO", "BA"), default=None)
    ap.add_argument("--limit-eps", type=int, default=None, help="cap episodes per group (smoke)")
    args = ap.parse_args()
    modes = [bool(args.search), args.eval_fixed is not None,
             args.eval_dpp_c2 is not None, args.eval_tuned_c2 is not None]
    if sum(modes) != 1:
        ap.error("exactly one mode: --search | --eval-fixed RB BO BA | --eval-dpp-c2 BO BA | --eval-tuned-c2 BO BA")
    if args.search:
        run_search(stage1_only=bool(args.stage1_only), limit_candidates=args.limit_candidates)
    elif args.eval_fixed is not None:
        rb, bo, ba = (float(x) for x in args.eval_fixed)
        run_eval("fixed", rb, bo, ba, lambda: ParamEdgePolicy(rb, bo, ba),
                 "v35_c2baselines_fixed.csv", args.limit_eps)
    elif args.eval_dpp_c2 is not None:
        bo, ba = (float(x) for x in args.eval_dpp_c2)
        run_eval("dpp_c2", "dynamic", bo, ba, lambda: DppC2Policy(bo, ba),
                 "v35_c2baselines_dpp.csv", args.limit_eps)
    else:
        bo, ba = (float(x) for x in args.eval_tuned_c2)
        run_eval("tuned_c2", "dynamic", bo, ba, lambda: TunedC2Policy(bo, ba),
                 "v35_c2baselines_tuned.csv", args.limit_eps)


if __name__ == "__main__":
    main()