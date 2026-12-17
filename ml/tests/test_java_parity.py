"""Mandatory Java-vs-Python parity gate (Phase 4 update).

Runs Java iFogSim2 (via built classes + repo JDK 21, same classpath as run.ps1)
and the Python twin side-by-side on: v35 val_N6 derated ep0 and v35 val_N32
faulty ep0 (both with -Dbackfill.capacityMode=TRACE so Java replays
capacity.csv, matching the twin's variable-token loading), plus one Phase-3
nominal episode as a CONSTANT-mode regression.  x 5 policies.
Exact: conservation totals + outage counts. <=1% rel: means/peak/drainMean/
backDelivered/jain. <=2%: p95/p99 (12k reservoir sampler replication included).

Phase-4 additions (primary-run only; never run by Track-A workers):
  * imperfect control plane on val_N6 derated ep0 x {fifo, ratelimit} via
    -Dbackfill.controlPlaneMode=IMPERFECT + telemetryDelayTicks /
    telemetryLossPct / grantDelayTicks sysprops (names mirror the twin
    kwargs; Track B owns the Java parsing).  Exact counts where
    deterministic, <=1% rel means, <=2% p95/p99.
  * finite buffer + TTL on val_N6 derated ep0 x fifo (edgeBufferCapacity
    =2000, packetTtlS=60 both sides): droppedNew/Back/TTL keys exact,
    plr/goodput <=1% rel, conservation checked on both sides.
  * bufaware on val_N6 derated ep0 (Phase 4-Diag; freshSloMissRate
    compared whenever the Java run CSV carries that column).
  * param_edge on val_N6 derated ep0 with the fixed vector
    (r_b, beta_occ, beta_age) = (0.5, 0.8, 0.2): Java via
    -Dbackfill.paramEdgeRb/.paramEdgeBetaOcc/.paramEdgeBetaAge, twin via
    run_episode(policy_key="param_edge", param_edge=(0.5, 0.8, 0.2)).
Switch-lag switching parity is a primary-run manual case (RunMain is
static-policy; no macro switching to drive from here).
"""
import csv
import glob
import json
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "env"))
from backfill_twin import run_episode  # noqa: E402

# (episode, capacity_trace?) -- v35 episodes replay capacity.csv in Java via
# -Dbackfill.capacityMode=TRACE; the Phase-3 nominal episode has no capacity.csv
# and must stay in CONSTANT mode (exact Phase-3 parity regression).
EPISODES = [
    ("data/traces/v35_val_N6_derated/ep000", True),
    ("data/traces/v35_val_N32_faulty/ep000", True),
    ("data/traces/v1_v2_train_nominal/c0_ep000", False),
]
POLICIES = ["fifo", "rr", "ratelimit", "newfirst", "adaptive"]
EXACT_KEYS = ["genNew", "genBack", "delivNew", "delivBack", "leftNew", "leftBack", "outages"]
REL1_KEYS = ["newDelayMean", "backDelayMean", "backlogPeak", "drainMean", "jainBackfill"]
DROP_KEYS = ["droppedNew", "droppedBack", "droppedTTLNew", "droppedTTLBack"]
JAVA = ROOT / "tools" / "jdk-21.0.12.1+1" / "bin" / "java.exe"
OUT = ROOT / "ml" / "tests" / "_parity_out"


def java_classpath():
    jars = sorted(glob.glob(str(ROOT / "iFogSim2-vendor" / "jars" / "**" / "*.jar"), recursive=True))
    return ";".join([str(ROOT / "sim" / "build" / "classes"),
                     str(ROOT / "sim" / "build" / "vendor")] + jars)


def run_java(ep_rel, policy, seed=0, capacity_trace=False, extra_props=None):
    ep_abs = str((ROOT / ep_rel).resolve())
    out_dir = OUT / Path(ep_rel).name / Path(ep_rel).parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(JAVA), "-Xmx3g", f"-Dbackfill.traceDir={ep_abs}"]
    if capacity_trace:
        cmd.append("-Dbackfill.capacityMode=TRACE")
    for prop in (extra_props or []):
        cmd.append(f"-Dbackfill.{prop}")
    cmd += ["-cp", java_classpath(),
            "backfill.run.RunMain", policy, "trace", str(seed), str(out_dir)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=1200)
    assert r.returncode == 0, f"java failed {ep_rel} {policy}:\n{r.stdout}\n{r.stderr}"
    run_csv = out_dir / f"run_trace_s{seed}_{policy}_run.csv"
    with open(run_csv, newline="") as f:
        return next(csv.DictReader(f))


def rel_err(a, b):
    if b == 0:
        return 0.0 if a == 0 else float("inf")
    return abs(a - b) / abs(b)


@pytest.mark.parametrize("ep_rel,capacity_trace", EPISODES)
@pytest.mark.parametrize("policy", POLICIES)
def test_java_python_parity(ep_rel, capacity_trace, policy):
    j = run_java(ep_rel, policy, seed=0, capacity_trace=capacity_trace)
    t0 = time.time()
    tracemalloc.start()
    m = run_episode(str(ROOT / ep_rel), policy, seed=0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall = time.time() - t0
    print(f"\n[parity] ep={ep_rel} policy={policy} twin_wall={wall:.2f}s "
          f"ticks/s={6550/wall:.0f} episodes/s={1/wall:.2f} py_peak_MB={peak/1e6:.1f}")
    for k in EXACT_KEYS:
        assert int(j[k]) == int(m[k]), f"{ep_rel} {policy} {k}: java={j[k]} twin={m[k]}"
    # Phase-4 combined drop columns when Java emits them (zero in ideal):
    # java droppedNew = twin buffer drops + TTL drops.
    if "droppedNew" in j:
        assert int(j["droppedNew"]) == int(m["droppedNew"]) + int(m["droppedTTLNew"])
    if "droppedBack" in j:
        assert int(j["droppedBack"]) == int(m["droppedBack"]) + int(m["droppedTTLBack"])
    for k in REL1_KEYS:
        e = rel_err(float(m[k]), float(j[k]))
        assert e <= 0.01, f"{ep_rel} {policy} {k}: java={j[k]} twin={m[k]} rel={e:.4f}"
    # backDelivered ratio
    jb = int(j["delivBack"]) / max(1, int(j["genBack"]))
    tb = m["delivBack"] / max(1, m["genBack"])
    assert rel_err(tb, jb) <= 0.01, f"{ep_rel} {policy} backDelivered java={jb} twin={tb}"
    if "freshSloMissRate" in j:
        _jf = float(j["freshSloMissRate"]); _tf = float(m["freshSloMissRate"])
        assert rel_err(_tf, _jf) <= 0.01 or abs(_tf - _jf) < 1e-12,             f"{ep_rel} {policy} freshSloMissRate: java={_jf} twin={_tf}"
    for k in ["newDelayP95", "backDelayP95", "newDelayP99", "backDelayP99"]:
        e = rel_err(float(m[k]), float(j[k]))
        assert e <= 0.02, f"{ep_rel} {policy} {k}: java={j[k]} twin={m[k]} rel={e:.4f} (reservoir tolerance)"
    # drains count is outage/drain-structure dependent; allow small deviation only via rel check on mean above
    print(f"[parity-ok] {ep_rel} {policy} gen={m['genNew']}+{m['genBack']} "
          f"newMean={m['newDelayMean']:.4f} backMean={m['backDelayMean']:.4f} peak={m['backlogPeak']}")


def _assert_means_parity(j, m, label):
    if "freshSloMissRate" in j:
        _jf = float(j["freshSloMissRate"]); _tf = float(m["freshSloMissRate"])
        assert rel_err(_tf, _jf) <= 0.01 or abs(_tf - _jf) < 1e-12,             f"{label} freshSloMissRate: java={_jf} twin={_tf}"
    for k in REL1_KEYS:
        e = rel_err(float(m[k]), float(j[k]))
        assert e <= 0.01, f"{label} {k}: java={j[k]} twin={m[k]} rel={e:.4f}"
    for k in ["newDelayP95", "backDelayP95", "newDelayP99", "backDelayP99"]:
        e = rel_err(float(m[k]), float(j[k]))
        assert e <= 0.02, f"{label} {k}: java={j[k]} twin={m[k]} rel={e:.4f}"


@pytest.mark.parametrize("policy", ["fifo", "ratelimit"])
def test_java_python_parity_imperfect(policy):
    """Phase-4 imperfect control plane: telemetry delay 3 ticks, loss 2%,
    grant delay 1 tick (static policy; no switching). Primary-run only."""
    ep_rel = "data/traces/v35_val_N6_derated/ep000"
    props = ["controlPlaneMode=IMPERFECT", "telemetryDelayTicks=3",
             "telemetryLossPct=2", "grantDelayTicks=1"]
    j = run_java(ep_rel, policy, seed=0, capacity_trace=True, extra_props=props)
    m = run_episode(str(ROOT / ep_rel), policy, seed=0,
                    control_plane_mode="imperfect", telemetry_delay_ticks=3,
                    telemetry_loss_pct=2, grant_delay_ticks=1)
    for k in EXACT_KEYS:
        assert int(j[k]) == int(m[k]), f"imperfect {policy} {k}: java={j[k]} twin={m[k]}"
    _assert_means_parity(j, m, f"imperfect {policy}")


def test_java_python_parity_finite_buffer_ttl():
    """Finite edge buffer (2000) + packet TTL (60 s), fifo, val_N6 derated.
    Primary-run only; prop names mirror twin kwargs (Track B parses)."""
    ep_rel = "data/traces/v35_val_N6_derated/ep000"
    props = ["edgeBufferCapacity=2000", "packetTTLSeconds=60"]
    j = run_java(ep_rel, "fifo", seed=0, capacity_trace=True, extra_props=props)
    m = run_episode(str(ROOT / ep_rel), "fifo", seed=0,
                    edge_buffer_capacity=2000, packet_ttl_s=60.0)
    # Java emits COMBINED droppedNew/droppedBack (buffer+TTL); twin keeps
    # buffer and TTL causes in separate keys (spec task 2b) — compare sums.
    for k in ["droppedNew", "droppedBack", "plr", "goodput"]:
        assert k in j, f"java run CSV missing Phase-4 key {k}"
        assert k in m, f"twin metrics missing Phase-4 key {k}"
    for k in EXACT_KEYS:
        assert int(j[k]) == int(m[k]), f"finite-buffer {k}: java={j[k]} twin={m[k]}"
    assert int(j["droppedNew"]) == int(m["droppedNew"]) + int(m["droppedTTLNew"])
    assert int(j["droppedBack"]) == int(m["droppedBack"]) + int(m["droppedTTLBack"])
    for k in ("plr", "goodput"):
        e = rel_err(float(m[k]), float(j[k]))
        assert e <= 0.01 or abs(float(m[k]) - float(j[k])) < 1e-12, \
            f"finite-buffer {k}: java={j[k]} twin={m[k]} rel={e:.4f}"
    _assert_means_parity(j, m, "finite-buffer fifo")
    # Conservation: java droppedNew is combined (buffer+TTL); twin separate.
    assert int(j["genNew"]) == int(j["delivNew"]) + int(j["leftNew"]) + int(j["droppedNew"])
    assert int(j["genBack"]) == int(j["delivBack"]) + int(j["leftBack"]) + int(j["droppedBack"])
    assert int(m["genNew"]) == int(m["delivNew"]) + int(m["leftNew"]) \
        + int(m["droppedNew"]) + int(m["droppedTTLNew"])
    assert int(m["genBack"]) == int(m["delivBack"]) + int(m["leftBack"]) \
        + int(m["droppedBack"]) + int(m["droppedTTLBack"])


def test_java_python_parity_bufaware():
    """Phase 4-Diag bufaware parity combo on val_N6 derated ep0 (ideal,
    capacity TRACE).  Primary-run only (needs built Java classes)."""
    ep_rel = "data/traces/v35_val_N6_derated/ep000"
    j = run_java(ep_rel, "bufaware", seed=0, capacity_trace=True)
    m = run_episode(str(ROOT / ep_rel), "bufaware", seed=0)
    for k in EXACT_KEYS:
        assert int(j[k]) == int(m[k]), f"bufaware {k}: java={j[k]} twin={m[k]}"
    if "droppedNew" in j:
        assert int(j["droppedNew"]) == int(m["droppedNew"]) + int(m["droppedTTLNew"])
    if "droppedBack" in j:
        assert int(j["droppedBack"]) == int(m["droppedBack"]) + int(m["droppedTTLBack"])
    _assert_means_parity(j, m, "bufaware")


def test_java_python_parity_param_edge():
    """Phase 4-Duel param_edge fixed-vector parity combo on val_N6
    derated ep0 (ideal, capacity TRACE): constant action
    (0.5, 0.8, 0.2) = (r_b, beta_occ, beta_age) both sides.  Primary-run
    only (needs built Java classes with the param_edge policy/props)."""
    ep_rel = "data/traces/v35_val_N6_derated/ep000"
    props = ["paramEdgeRb=0.5", "paramEdgeBetaOcc=0.8", "paramEdgeBetaAge=0.2"]
    j = run_java(ep_rel, "param_edge", seed=0, capacity_trace=True, extra_props=props)
    m = run_episode(str(ROOT / ep_rel), "param_edge", seed=0, param_edge=(0.5, 0.8, 0.2))
    for k in EXACT_KEYS:
        assert int(j[k]) == int(m[k]), f"param_edge {k}: java={j[k]} twin={m[k]}"
    if "droppedNew" in j:
        assert int(j["droppedNew"]) == int(m["droppedNew"]) + int(m["droppedTTLNew"])
    if "droppedBack" in j:
        assert int(j["droppedBack"]) == int(m["droppedBack"]) + int(m["droppedTTLBack"])
    _assert_means_parity(j, m, "param_edge (0.5,0.8,0.2)")



def test_java_python_parity_param_edge_mlp():
    """Closed-loop param_edge MLP parity (Phase 4-Train-C): Java policy key
    'param_edge_mlp' with -Dbackfill.paramEdgeJson=<exported JSON> vs Python
    SB3 best_model env rollout (macro_k=5), val_N6 derated ep000, conds A+B.

    ASSUMED Impl-B naming (primary adjusts after Impl-B report if different):
    key 'param_edge_mlp', prop 'paramEdgeJson'.  CondB props passed here are
    only those with established prop names (control plane / telemetry /
    grant delay / buffer); coupled-stall prop name is pending Impl-B, so
    the Python CondB kwargs below omit coupled_stall to match the props
    actually passed.  Primary-run only; skips until JSON + best_model exist.
    """
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "ml" / "env"))
    from gym_env import BackfillSchedulingEnv  # noqa: E402
    from stable_baselines3 import PPO

    ep_rel = "data/traces/v35_val_N6_derated/ep000"
    json_path = ROOT / "models" / "param_edge_balanced_s101.json"
    run_dir = ROOT / "results" / "rl" / "param_edge_balanced_s101"
    if not json_path.exists() or not (run_dir / "best_model.zip").exists():
        pytest.skip("param_edge MLP json/best_model not exported yet")
    model = PPO.load(str(run_dir / "best_model"), device="cpu")
    conds = [
        ("A", {}, []),
        ("B", dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                   telemetry_loss_pct=2, grant_delay_ticks=1, edge_buffer_capacity=2000),
         ["controlPlaneMode=IMPERFECT", "telemetryDelayTicks=3", "telemetryLossPct=2",
          "grantDelayTicks=1", "edgeBufferCapacity=2000"]),
    ]
    for cond_label, kw, props in conds:
        j = run_java(ep_rel, "param_edge_mlp", seed=0, capacity_trace=True,
                     extra_props=[f"paramEdgeJson={json_path}"] + props)
        env = BackfillSchedulingEnv(episode_dir=str(ROOT / ep_rel), mode="param_edge",
                                    macro_k=5, **kw)
        obs, _ = env.reset(seed=0)
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _r, term, trunc, _i = env.step(act)
            done = term or trunc
        sim = env.sim
        if getattr(sim, "_kernel_active", False) and hasattr(sim, "_kernel_finish_sync"):
            sim._kernel_finish_sync()
        m = sim.metrics()
        for k in EXACT_KEYS:
            assert int(j[k]) == int(m[k]), f"param_edge_mlp cond{cond_label} {k}: java={j[k]} twin={m[k]}"
        if "droppedNew" in j:
            assert int(j["droppedNew"]) == int(m["droppedNew"]) + int(m["droppedTTLNew"])
        if "droppedBack" in j:
            assert int(j["droppedBack"]) == int(m["droppedBack"]) + int(m["droppedTTLBack"])
        if "slaV3" in j:
            e = rel_err(float(m["slaV3"]), float(j["slaV3"]))
            assert e <= 0.01, f"param_edge_mlp cond{cond_label} slaV3: java={j['slaV3']} twin={m['slaV3']} rel={e:.4f}"
        _assert_means_parity(j, m, f"param_edge_mlp cond{cond_label}")


def test_java_python_parity_fixed_c2():
    """Fixed-C2 parity: Java param_edge props rb=0.2/bo=0/ba=0.75 vs Python
    TwinSim ParamEdgePolicy(0.2, 0, 0.75) run_to_end, val_N6 derated ep0
    condA (ideal, capacity TRACE), mirroring the param_edge harness.
    Primary-run only."""
    ep_rel = "data/traces/v35_val_N6_derated/ep000"
    props = ["paramEdgeRb=0.2", "paramEdgeBetaOcc=0", "paramEdgeBetaAge=0.75"]
    j = run_java(ep_rel, "param_edge", seed=0, capacity_trace=True, extra_props=props)
    m = run_episode(str(ROOT / ep_rel), "param_edge", seed=0, param_edge=(0.2, 0.0, 0.75))
    for k in EXACT_KEYS:
        assert int(j[k]) == int(m[k]), f"fixed_c2 {k}: java={j[k]} twin={m[k]}"
    if "droppedNew" in j:
        assert int(j["droppedNew"]) == int(m["droppedNew"]) + int(m["droppedTTLNew"])
    if "droppedBack" in j:
        assert int(j["droppedBack"]) == int(m["droppedBack"]) + int(m["droppedTTLBack"])
    if "slaV3" in j:
        e = rel_err(float(m["slaV3"]), float(j["slaV3"]))
        assert e <= 0.01, f"fixed_c2 slaV3: java={j['slaV3']} twin={m['slaV3']} rel={e:.4f}"
    _assert_means_parity(j, m, "fixed_c2 (0.2,0,0.75)")


def test_java_python_parity_dpp_c2():
    """DPP-C2 parity: Java key 'dpp_c2' props dppC2BetaOcc=0/dppC2BetaAge=0.75
    (Fixed-C2 defaults) vs Python DppC2Policy(0.0, 0.75) from
    eval_c2baselines, val_N6 derated ep0 condA.  ASSUMED Impl-B naming as
    above; primary adjusts after Impl-B report if different.
    Primary-run only."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "ml"))
    from eval_c2baselines import DppC2Policy  # noqa: E402

    ep_rel = "data/traces/v35_val_N6_derated/ep000"
    props = ["dppC2BetaOcc=0.0", "dppC2BetaAge=0.75"]
    j = run_java(ep_rel, "dpp_c2", seed=0, capacity_trace=True, extra_props=props)
    m = run_episode(str(ROOT / ep_rel), DppC2Policy(0.0, 0.75), seed=0)
    for k in EXACT_KEYS:
        assert int(j[k]) == int(m[k]), f"dpp_c2 {k}: java={j[k]} twin={m[k]}"
    if "droppedNew" in j:
        assert int(j["droppedNew"]) == int(m["droppedNew"]) + int(m["droppedTTLNew"])
    if "droppedBack" in j:
        assert int(j["droppedBack"]) == int(m["droppedBack"]) + int(m["droppedTTLBack"])
    if "slaV3" in j:
        e = rel_err(float(m["slaV3"]), float(j["slaV3"]))
        assert e <= 0.01, f"dpp_c2 slaV3: java={j['slaV3']} twin={m['slaV3']} rel={e:.4f}"
    _assert_means_parity(j, m, "dpp_c2 (0,0.75)")
