"""V2 Phase-1 hard-gate verification suite (unified kernel).

Every gate runs on the ONE engine: `VecEdgeEnv` -> `unified_njit_prange`
(V1's event-driven kernel transplanted into `v1_unified_njit.py`, driven over
prange(E)). There is no delegation to a Python simulator.

Writes v2/reports/phase1_gate_receipts.json. Exit code 0 only if all 7 pass.
"""
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "gen"))
sys.path.insert(0, str(ROOT / "v2" / "models"))
sys.path.insert(0, str(ROOT / "ml" / "env"))

RECEIPTS = ROOT / "v2" / "reports" / "phase1_gate_receipts.json"
receipts = {}

VAL_EPS = [("v35_val_N6_derated", 0), ("v35_val_N6_derated", 1),
           ("v35_val_N6_faulty", 0), ("v35_val_N6_faulty", 1),
           ("v35_val_N32_derated", 0), ("v35_val_N32_derated", 1)]
CONDS = [("A", {}),
         ("B_loss0", dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=0,
                          grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)),
         ("B_loss2", dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                          grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True))]


def gate(name, status, **info):
    receipts[name] = {"status": status, **info}
    print(f"[GATE] {name}: {status} {json.dumps(info)[:400]}", flush=True)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- GATE 1
def gate1_freeze():
    guard = json.loads((ROOT / "v2" / "v1_freeze_guard.json").read_text(encoding="utf-8-sig"))
    mism = []
    for name, h in guard["models"].items():
        cur = sha256_file(ROOT / "models" / name)
        if cur.lower() != h.lower():
            mism.append(name)
    pm = sha256_file(ROOT / "paper" / "verified_metrics_manifest.json")
    if pm.lower() != guard["paper_manifest_sha256"].lower():
        mism.append("verified_metrics_manifest.json")
    gate("GATE1_v1_freeze", "PASS" if not mism else "FAIL",
         n_models=len(guard["models"]), mismatches=mism)


# ---------------------------------------------------------------- GATE 2
def gate2_parity():
    """Unified prange kernel vs V1 TwinSim on all 6 val episodes x 3 conditions."""
    from backfill_twin import ParamEdgePolicy, TwinSim
    from vec_edge_env import VecEdgeEnv

    detail = []
    worst = 0.0
    for cname, ckw in CONDS:
        specs = [(ROOT / "data" / "traces" / sp / f"ep{epi:03d}", ckw) for sp, epi in VAL_EPS]
        env = VecEdgeEnv(n_envs=len(specs), n_max=64, ticks=6550)
        env.reset_from_v1_paths(specs)
        assert env.engine_mode == "unified_njit_prange", env.engine_mode
        done = np.zeros(len(specs), dtype=np.int8)
        for _ in range(1400):
            _, _, _, _, done, _ = env.step_mode(1)
            if done.all():
                break
        for e, (sp, epi) in enumerate(VAL_EPS):
            ep = ROOT / "data" / "traces" / sp / f"ep{epi:03d}"
            v1 = TwinSim(str(ep), **ckw).run_to_end(ParamEdgePolicy(0.2, 0.0, 0.75))
            m = env._ub.metrics(e)
            bd = (int(v1["delivBack"]) / int(v1["genBack"])) if int(v1["genBack"]) else 1.0
            ref = {
                "slaV3": v1["slaV3"],
                "fresh": v1["newDelayMean"] / 0.5 + v1["newDelayP95"] / 2.0 + 25.0 * v1["freshSloMissRate"],
                "back": v1["backDelayMean"] / 30.0 + v1["backDelayP95"] / 60.0 + v1["drainMean"] / 30.0,
                "newP95": v1["newDelayP95"], "backP95": v1["backDelayP95"],
                "goodput": v1["goodput"], "backDelivered": bd,
                "delivBack": float(v1["delivBack"]), "delivNew": float(v1["delivNew"]),
            }
            got = {
                "slaV3": m["slaV3"], "fresh": m["pillar_fresh"], "back": m["pillar_back"],
                "newP95": m["newDelayP95"], "backP95": m["backDelayP95"],
                "goodput": m["goodput"], "backDelivered": m["backDelivered"],
                "delivBack": float(m["delivBack"]), "delivNew": float(m["delivNew"]),
            }
            checks = {k: abs(float(got[k]) - float(ref[k])) for k in ref}
            checks["conservation"] = abs(float(m["conservation_err"]))
            mx = max(checks.values())
            worst = max(worst, mx)
            detail.append({"episode": f"{sp}/ep{epi:03d}", "cond": cname, "max_abs_diff": mx, **checks})
    gate("GATE2_v1_physics_parity", "PASS" if worst < 1e-6 else "FAIL",
         n_episodes=len(detail), max_abs_diff=worst, target="<1e-6",
         engine="unified_njit_prange", detail=detail)


# ---------------------------------------------------------------- GATE 3
def gate3_shadow_causality():
    """Adversarial live-mutation test directly on the unified prange kernel.

    Two identical envs receive identical non-zero actions from a randomly
    initialised ShadowNet-V2. One env's live queue on a DOWN edge is mutated.
    While the edge stays down the shadow state must be bit-identical
    (pre_recovery_max_abs_diff == 0.0); once a fresh believed-up report
    arrives the shadow must diverge (post_recovery_diff > 0).
    """
    import torch
    from shadownet_v2 import ShadowNetV2ActorCritic
    from vec_edge_env import VecEdgeEnv

    forbidden = ("live_", "true_delay", "true_loss", "true_is_down", "live_qn", "live_qb")
    import shadow_observer
    src = inspect.getsource(shadow_observer)
    bad = [t for t in forbidden if t in src]
    sig_ok = "live" not in " ".join(inspect.signature(shadow_observer.observe).parameters).lower()

    n_mut = 0
    pre_max = 0.0
    grant_pre_max = 0.0
    post_list = []
    runs = 0
    for rep in range(12):
        sp, epi = VAL_EPS[rep % len(VAL_EPS)]
        ep = ROOT / "data" / "traces" / sp / f"ep{epi:03d}"
        kw = CONDS[2][1]
        from backfill_twin import TwinSim
        n = int(TwinSim(str(ep)).n)
        envA = VecEdgeEnv(n_envs=1, n_max=n, ticks=6550)
        envB = VecEdgeEnv(n_envs=1, n_max=n, ticks=6550)
        envA.reset_from_v1_paths([(ep, kw)])
        envB.reset_from_v1_paths([(ep, kw)])
        torch.manual_seed(1000 + rep)
        model = ShadowNetV2ActorCritic()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.3)
        h = torch.zeros(1, 32)
        mutated = -1
        pre_rep = 0.0
        pre_grant_rep = 0.0
        ever_up = False
        for macro in range(1400):
            g = torch.randn(1, 18)
            x = torch.randn(1, n, 10)
            mask = torch.ones(1, n)
            with torch.no_grad():
                out = model(g, x, mask, h)
                h = out["h"]
                rb = float(np.clip(out["delta_rb"].numpy()[0], -0.2, 0.65))
                dn = np.clip(out["delta_n"].numpy(), -2, 2)
                db = np.clip(out["delta_b"].numpy(), -2, 2)
            ubA, ubB = envA._ub, envB._ub
            if mutated < 0 and int(ubA.ki[0, 3]) > 50:
                for i in range(n):
                    if (int(ubA.link_up[0, i]) == 0
                            and int(ubA.new_len[0, i]) + int(ubA.back_len[0, i]) > 0):
                        mutated = i
                        ubB.mutate_live(0, i)
                        n_mut += 1
                        break
            if mutated >= 0:
                d = 0.0
                for arrA, arrB in ((ubA.sh_newc, ubB.sh_newc), (ubA.sh_backc, ubB.sh_backc),
                                   (ubA.sh_headn, ubB.sh_headn), (ubA.sh_headb, ubB.sh_headb),
                                   (ubA.sh_bel, ubB.sh_bel), (ubA.sh_meann, ubB.sh_meann),
                                   (ubA.sh_meanb, ubB.sh_meanb), (ubA.sh_cumnew, ubB.sh_cumnew),
                                   (ubA.sh_cumb, ubB.sh_cumb), (ubA.sh_gentick, ubB.sh_gentick),
                                   (ubA.sh_link, ubB.sh_link), (ubA.sh_inflight, ubB.sh_inflight)):
                    d = max(d, float(np.nanmax(np.abs(np.nan_to_num(arrA - arrB)))))
                dg = float(np.nanmax(np.abs(ubA.grant_cnt - ubB.grant_cnt)))
                if int(ubA.sh_bel[0, mutated]) == 1 and int(ubB.sh_bel[0, mutated]) == 1:
                    # first believed-up window after mutation: the shadow now may
                    # legitimately see the injected backlog; the pre-window is over.
                    if d > 0:
                        post_list.append(d)
                        break
                    ever_up = True
                if int(ubA.link_up[0, mutated]) == 0 and not ever_up:
                    pre_rep = max(pre_rep, d)
                    pre_grant_rep = max(pre_grant_rep, dg)
            envA.step(np.array([rb]), dn, db)
            envB.step(np.array([rb]), dn, db)
            if envA._ub.ki[0, 34] == 1:
                break
        pre_max = max(pre_max, pre_rep)
        grant_pre_max = max(grant_pre_max, pre_grant_rep)
        runs += 1
    post = min(post_list) if post_list else 0.0
    status = "PASS" if (sig_ok and not bad and n_mut >= 10 and pre_max == 0.0 and post > 0) else "FAIL"
    gate("GATE3_shadow_causality", status, forbidden_names_in_source=bad,
         signature_shadow_only=bool(sig_ok), n_mutated_envs=n_mut, n_runs=runs,
         pre_recovery_max_abs_diff=pre_max, post_recovery_diff=post,
         pre_grant_pop_diff=grant_pre_max,
         note="unified kernel; mutated at first down-edge-with-backlog; random-weight ShadowNet-V2 actions identical for both envs")


# ---------------------------------------------------------------- GATE 4
def gate4_procedural(n_eps=1024):
    from procedural_gen import ProceduralEnvGen, HardRegretSampler
    from vec_edge_env import VecEdgeEnv
    rng = np.random.default_rng(123)
    gen = ProceduralEnvGen(n_max=48, ticks=6550, regret_sampler=HardRegretSampler({"compound": 3.0}))
    E = 16
    cons_err = []
    nan_hits = 0
    clean = 0
    total = 0
    batches = 0
    done_eps = 0
    while done_eps < n_eps:
        stage = (done_eps % 3) + 1
        batch = gen.generate(stage=stage, n_envs=E, seed=int(rng.integers(0, 1 << 30)))
        env = VecEdgeEnv(n_envs=E, n_max=48, ticks=6550)
        env.reset_from_episode_arrays(batch)
        clean += int(np.sum(batch["condB"] == 0))
        total += E
        for _ in range(60):
            drb = rng.uniform(-0.2, 0.65, E)
            dn = rng.uniform(-2, 2, (E, 48))
            db = rng.uniform(-2, 2, (E, 48))
            g, x, mask, rew, done, info = env.step(drb, dn, db)
            if not (np.isfinite(rew).all() and np.isfinite(info["sla_v3"]).all()):
                nan_hits += 1
        cons_err.extend(np.abs(info["conservation_err"]).tolist())
        done_eps += E
        batches += 1
    n_bad = int(np.sum(np.array(cons_err) > 1e-9))
    frac_clean = clean / total
    gate("GATE4_procedural_conservation", "PASS" if (n_bad == 0 and nan_hits == 0) else "FAIL",
         n_episodes=done_eps, batches=batches, conservation_errors=n_bad, nan_batches=nan_hits,
         frac_clean=round(frac_clean, 3))


# ---------------------------------------------------------------- GATE 5
def gate5_model_parity():
    import torch
    from shadownet_v2 import ShadowNetV2ActorCritic, GRU_H
    from json_codec import export_to_json, load_from_json
    torch.manual_seed(11)
    maxdiff = 0.0
    for trial in range(2):
        model = ShadowNetV2ActorCritic().eval()
        if trial == 1:
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
        export_to_json(model, str(ROOT / "v2" / "models" / "_gate5_shadownet.json"))
        ref, _ = load_from_json(str(ROOT / "v2" / "models" / "_gate5_shadownet.json"))
        B, N = 3, 10
        h_t = torch.zeros(B, GRU_H)
        hn = np.zeros((B, GRU_H))
        for _ in range(50):
            g = torch.randn(B, 18)
            x = torch.randn(B, N, 10)
            mask = torch.ones(B, N)
            mask[0, 7:] = 0
            with torch.no_grad():
                out = model(g, x, mask, h_t)
            h_t = out["h"]
            res = ref.forward(g.numpy(), x.numpy(), mask.numpy(), hn)
            hn = res["h"]
            for k in ("h", "delta_rb", "delta_n", "delta_b"):
                maxdiff = max(maxdiff, float(np.max(np.abs(out[k].numpy().astype(np.float64) - res[k]))))
    gate("GATE5_model_json_parity", "PASS" if maxdiff < 1e-6 else "FAIL",
         sequences=100, max_abs_diff=maxdiff, target="<1e-6")


# ---------------------------------------------------------------- GATE 6
def gate6_throughput():
    from procedural_gen import ProceduralEnvGen
    from vec_edge_env import VecEdgeEnv
    rows = {}
    for E in (16, 32, 64):
        # E=64 rings at the V1-exact sizing exceed the host memory budget for a
        # full 6550-tick episode; measured on a 2000-tick episode instead and
        # flagged in the receipt (rates are per macro step, density unchanged).
        ticks = 6550 if E < 64 else 2000
        gen = ProceduralEnvGen(n_max=48, ticks=ticks)
        batch = gen.generate(stage=2, n_envs=E, seed=99)
        env = VecEdgeEnv(n_envs=E, n_max=48, ticks=ticks)
        env.reset_from_episode_arrays(batch)
        env.step_mode(1)  # JIT warm
        env.reset_from_episode_arrays(batch)
        t0 = time.time()
        nsteps = 0
        while nsteps < 30:
            env.step_mode(1)
            nsteps += 1
        dt = time.time() - t0
        vec_calls = nsteps / dt
        env_steps = E * vec_calls
        rows[f"E{E}"] = {"ticks": ticks, "vec_calls_per_s": round(vec_calls, 1),
                         "env_macro_steps_per_s": round(env_steps, 1),
                         "projected_15M_steps_h_on_4vCPU": round(15_000_000 / env_steps * (E / 4.0) / 3600.0, 2)}
    mx = max(v["env_macro_steps_per_s"] for v in rows.values())
    gate("GATE6_throughput", "PASS" if mx >= 4000 else "FAIL",
         cpu_count=os.cpu_count(), results=rows, pass_metric="env_macro_steps_per_s >= 4000 (target 5000)",
         note="unified prange kernel; vec_calls_per_s = batch step() calls/s")


# ---------------------------------------------------------------- GATE 7
def gate7_no_test_leakage():
    from procedural_gen import assert_no_test_paths, train_episode_dirs, FORBIDDEN_TEST_PREFIXES
    raised = False
    try:
        assert_no_test_paths(["data/traces/v35_test_N6_derated/ep000"])
    except AssertionError:
        raised = True
    eps = train_episode_dirs(".")
    leaked = [p for p in eps if any(f in p.replace("\\", "/").lower() for f in FORBIDDEN_TEST_PREFIXES)]
    hits = []
    for p in (ROOT / "v2").rglob("*.py"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pref in FORBIDDEN_TEST_PREFIXES:
            if pref in txt.lower() and p.name not in ("procedural_gen.py", "prepare_trainval_dataset.py", "run_v2_phase1_gates.py"):
                hits.append(f"{p.name}:{pref}")
    gate("GATE7_zero_test_leakage", "PASS" if (raised and not leaked and not hits) else "FAIL",
         negative_assertion_raised=raised, train_allowlist_episodes=len(eps),
         leaked_paths=leaked, forbidden_string_hits=hits)


if __name__ == "__main__":
    t0 = time.time()
    (ROOT / "v2" / "reports").mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    all_gates = [("1", gate1_freeze), ("2", gate2_parity), ("3", gate3_shadow_causality),
                 ("4", gate4_procedural), ("5", gate5_model_parity), ("6", gate6_throughput),
                 ("7", gate7_no_test_leakage)]
    for k, fn in all_gates:
        if only is None or k in only:
            fn()
    receipts["_meta"] = {"elapsed_s": round(time.time() - t0, 1), "host_cpus": os.cpu_count(),
                         "engine": "unified_njit_prange"}
    if RECEIPTS.exists() and only is not None:
        old = json.loads(RECEIPTS.read_text())
        old.update(receipts)
        receipts = old
    RECEIPTS.write_text(json.dumps(receipts, indent=1))
    n_pass = sum(1 for k, v in receipts.items() if isinstance(v, dict) and v.get("status") == "PASS")
    n_fail = sum(1 for k, v in receipts.items() if isinstance(v, dict) and v.get("status") == "FAIL")
    print(f"\nGATES: {n_pass} PASS, {n_fail} FAIL  (receipts -> {RECEIPTS})")
    sys.exit(0 if n_fail == 0 else 1)


