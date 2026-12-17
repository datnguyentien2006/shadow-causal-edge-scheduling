"""Phase 5A Java test orchestrator (primary-owned execution, sequential).

Runs the frozen Phase-4 controllers on held-out test splits through the REAL
Java simulator.  Default execution is BATCH mode via the Phase-5A
BatchRunMain positional mode (policy-outer chunks, tick disabled, summary
aggregates consumed; --jobs-mode opts into ep-grouped TSV jobs); --batch off falls back to the
original per-episode RunMain harness (one JVM per episode), executed on the
same ProcessPool engine (workers run Java chunks and parse outputs inside
the worker; a SINGLE parent process appends/dedups/fsyncs CSV rows).

JAVA INVOCATIONS
  Positional (default): BatchRunMain <chunkOutDir> <policyKey> <seed>
    <epDir...> with -Dbackfill.disableTickCsv=true.  Chunks group by
    (split, cond, variant props, controller-config) then episode order:
    up to --chunk-size EPISODES (default 12) of the SAME controller per JVM.
    Summaries at <chunkOutDir>/<traceLabel>/run_trace_s<seed>_<key>_run.csv.
  Jobs (opt-in --jobs-mode): BatchRunMain --jobs <jobs.tsv> (ep-grouped,
    max 3 episode dirs, --chunk-size JOBS/chunk); see jobs_tsv_lines.
  Single (--batch off): RunMain <key> trace <seed> <outDir> <runName> <epDir>
    Summary: <outDir>/<runName>_run.csv (+ _tick.csv).

Common JVM props: -Dbackfill.capacityMode=TRACE when all chunk episodes
contain capacity.csv; then condition/variant + controller props as -D
(positional) or per-job TSV fields (jobs mode).  Batch mode
adds ParallelGC flags; heap is per-class RAM-aware (see --workers/--xmx-*).

CONTROLLER MAPPING (final Java keys)
  param_edge_mlp  key param_edge_mlp, seeds 101..505 (--seeds; sim seed 0;
                    seed column = model seed), prop
                    backfill.paramEdgeJson=models/param_edge_balanced_s{seed}.json
  fixed_c2        key param_edge, paramEdgeRb=0.2 / paramEdgeBetaOcc=0 /
                    paramEdgeBetaAge=0.75, seed label "fixed"
  dpp_c2          key dpp_c2, dppC2BetaOcc=0.0 / dppC2BetaAge=0.75, "fixed"
  dpp_buf_fixed   key dpp_buf_fixed, no props, seed label "fixed"
  dpp             key lyapunov_dpp, no props, seed label "fixed"
  tuned_v3        key tuned_v3, no props, seed label "fixed"
  fifo/rl_25/rl_50/rl_75/newfirst/drr  Java keys identical to labels, "fixed"
  --pareto adds fresh_mlp / backfill_mlp (key param_edge_mlp + fresh/backfill
  JSONs), seeds 101,202,303, on PARETO_SPLITS.

CONDITIONS: A = no control props (IDEAL defaults) + TRACE capacity when
capacity.csv present.  B = IMPERFECT/delay3/loss2/grant1/buffer2000/stall
props (COND_B from eval_p4prep; prop names per RunMain.applyPhase4Props).

TICK REGIME AGGREGATION: each episode's _tick.csv is streamed row-by-row.
Brownout: capacity.csv eff_tokens(tick)<60 (tick index derived from row t as
round((t-0.001)/0.1), eval_sweep.regime_at semantics; missing capacity.csv ->
grantedNew+grantedBack<60 fallback, flagged here as non-capacity-faithful).
Storm: any edge with an up-transition within the last 5.0 s whose CURRENT
e*_back>0 (mirrors eval_sweep's last_up_time/backlog test).  Compound=both.
Per-regime tick counts, backlogTot means and act_rb/act_bo/act_ba means
(NaN when the act_* tick columns are absent) are appended to the schema.  Batch modes (positional + jobs) consume Java summary regime_*
aggregates (all 20 required; absent -> failure, no row).  Legacy
--batch off always aggregates from _tick.csv (deleted after aggregation
unless --keep-ticks).

STRESS SWEEPS (--sweep {2a,2b,2c}; core set param_edge_mlp seeds +
dpp_c2/fixed_c2/dpp_buf_fixed/fifo/rl_25; --seeds/--limit-eps-per-split and
an explicit --controllers filter still apply; --splits/--conditions/--pareto
are overridden by the sweep design; default --out results/p5a/sweep<s>.csv):
  2a test_N6 derated+faulty, CondB variants delay{0,100,300,500}ms x loss2,
     loss{0,2,5}% x delay3, lag{0,30,50}% (+switchLagTicks=2 when >0).
     The shared base config (delay3/loss2/lag0) appears on all three axes and
     is DEDUPED to a single variant "base" (delay100/loss0/lag0 variants for
     the 300ms/loss2/lag0 points are therefore not emitted separately).
  2b test_N6, CondB buffer {500,1000,2000,4000,0} (labels buf500...buf0;
     buf2000 is the base config but kept under its own label per spec).
  2c iot_sensor_test_1x / iot_sensor_test_10x / iot_sensor_test (60x) x A/B;
     split field uses the normalized labels iot_sensor_test_{1x,10x,60x}
     (60x reads directory iot_sensor_test), variant = timescale label.

RESUME/SCHEMA: output CSV primary key is
(split, condition, episode_id, controller, seed, variant).  Append-only,
flush+fsync per row.  If an existing output file's header differs from the
current schema (e.g. a pre-tick-columns file), the run aborts with a clear
message unless --force-new truncates it first.  Watchdog: abort if no new
row for --stall-seconds (default 300 s); per-episode/chunk subprocess
timeouts scale with edge count (chunk: sum over episodes).  Weak statics
newfirst/drr/rl_50 are trimmed on test_N64/test_N100 splits unless
--no-trim-weak-heavy.  Dominated controllers (dpp, newfirst, drr, rl_50,
rl_75) are not scheduled on any split unless --include-dominated (sweeps
unaffected; completed rows untouched).  --probe-rows N processes at most N new rows across
workers, cleanly shuts down, and prints effective s/row plus raw
remaining-plan counts.
"""
import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "traces"
JAVA_OUT_ROOT = ROOT / "results" / "p5a" / "java_runs"

DEFAULT_SPLITS = [
    "v35_test_N6_derated", "v35_test_N6_faulty",
    "v35_crossnode_N6_derated", "v35_crossnode_N6_faulty",
    "v35_ghent_unseen_N6_derated", "v35_ghent_unseen_N6_faulty",
    "iot_sensor_test",
    "v35_test_N64_derated", "v35_test_N64_faulty",
    "v35_test_N100_derated", "v35_test_N100_faulty",
]
PARETO_SPLITS = [
    "v35_test_N6_derated", "v35_test_N6_faulty", "iot_sensor_test",
    "v35_test_N64_derated", "v35_test_N64_faulty",
]


def cond_b_props(delay_ticks=3, loss_pct=2, buffer_capacity=2000,
                 lag_pct=0, lag_ticks=0):
    """Condition-B system props (base = COND_B of eval_p4prep)."""
    props = [
        "controlPlaneMode=IMPERFECT",
        f"telemetryDelayTicks={int(delay_ticks)}",
        f"telemetryLossPct={int(loss_pct)}",
        "grantDelayTicks=1",
        f"edgeBufferCapacity={int(buffer_capacity)}",
        "coupledStallMode=true",
    ]
    if int(lag_pct) > 0:
        props += [f"switchLagPct={int(lag_pct)}",
                  f"switchLagTicks={int(lag_ticks)}"]
    return props


COND_B_PROPS = cond_b_props()
# (label, java_key, controller props template, seed labels)
CONTROLLERS = [
    ("param_edge_mlp", "param_edge_mlp",
     ["paramEdgeJson={ROOT}/models/param_edge_balanced_s{seed}.json"],
     [101, 202, 303, 404, 505]),
    ("fixed_c2", "param_edge",
     ["paramEdgeRb=0.2", "paramEdgeBetaOcc=0", "paramEdgeBetaAge=0.75"], ["fixed"]),
    ("dpp_c2", "dpp_c2",
     ["dppC2BetaOcc=0.0", "dppC2BetaAge=0.75"], ["fixed"]),
    ("dpp_buf_fixed", "dpp_buf_fixed", [], ["fixed"]),
    ("dpp", "lyapunov_dpp", [], ["fixed"]),
    ("tuned_v3", "tuned_v3", [], ["fixed"]),
    ("fifo", "fifo", [], ["fixed"]),
    ("rl_25", "rl_25", [], ["fixed"]),
    ("rl_50", "rl_50", [], ["fixed"]),
    ("rl_75", "rl_75", [], ["fixed"]),
    ("newfirst", "newfirst", [], ["fixed"]),
    ("drr", "drr", [], ["fixed"]),
]
PARETO_CONTROLLERS = [
    ("fresh_mlp", "param_edge_mlp",
     ["paramEdgeJson={ROOT}/models/param_edge_fresh_s{seed}.json"], [101, 202, 303]),
    ("backfill_mlp", "param_edge_mlp",
     ["paramEdgeJson={ROOT}/models/param_edge_backfill_s{seed}.json"], [101, 202, 303]),
]
SWEEP_CONTROLLER_LABELS = [
    "param_edge_mlp", "dpp_c2", "fixed_c2", "dpp_buf_fixed", "fifo", "rl_25",
]
# (normalized split label, actual trace directory, timescale variant label)
SWEEP_2C_SPLITS = [
    ("iot_sensor_test_1x", "iot_sensor_test_1x", "1x"),
    ("iot_sensor_test_10x", "iot_sensor_test_10x", "10x"),
    ("iot_sensor_test_60x", "iot_sensor_test", "60x"),
]

REGIMES = ["normal", "reconnect_storm", "dc_brownout", "compound"]
TICK_FIELDS = (
    [f"ticks_{r}" for r in REGIMES]
    + [f"backlog_mean_{r}" for r in REGIMES]
    + [f"act_{a}_mean_{r}" for a in ("rb", "bo", "ba") for r in REGIMES]
)
OUT_FIELDS = ["split", "condition", "episode_id", "controller", "seed",
              "slaV3", "freshPillar", "backPillar", "plrOfflinePillar",
              "plrOnlinePillar", "undeliveredPillar", "slaV3Controllable",
              "freshSloMissRate", "newDelayMean", "newDelayP95",
              "backDelayMean", "backDelayP95", "drainMean", "plr",
              "plrOffline", "plrOnline", "goodput", "backDelivered",
              "backlogPeak", "generated", "delivered", "queued", "inFlight",
              "dropped", "conservation_err", "wall_s", "variant"] + TICK_FIELDS
PRIMARY_FIELDS = ("split", "condition", "episode_id", "controller", "seed", "variant")
TRIM_WEAK_HEAVY_LABELS = {"newfirst", "drr", "rl_50"}
HEAVY_SPLIT_MARKERS = ("test_N64", "test_N100")
DOMINATED_LABELS = {"dpp", "newfirst", "drr", "rl_50", "rl_75"}
_REGIME_ALIASES = {
    "storm": "reconnect_storm", "reconnect": "reconnect_storm",
    "brownout": "dc_brownout", "dc_brown": "dc_brownout",
}

_DT = 0.1
_EPS = 0.001
_STORM_WINDOW_S = 5.0


def java_classpath():
    import glob
    jars = sorted(glob.glob(str(ROOT / "iFogSim2-vendor" / "jars" / "**" / "*.jar"), recursive=True))
    return ";".join([str(ROOT / "sim" / "build" / "classes"),
                     str(ROOT / "sim" / "build" / "vendor")] + jars)


def java_exe():
    cand = ROOT / "tools" / "jdk-21.0.12.1+1" / "bin" / "java.exe"
    if cand.exists():
        return str(cand)
    if os.environ.get("JAVA_HOME"):
        return str(Path(os.environ["JAVA_HOME"]) / "bin" / "java.exe")
    return "java"


def _f(row, key, default=float("nan")):
    v = row.get(key) if row else None
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _num_edges(ep_dir):
    try:
        return int(json.loads((Path(ep_dir) / "meta.json").read_text())["num_edges"])
    except Exception:
        return 6


def _has_capacity(ep_dir):
    return (Path(ep_dir) / "capacity.csv").exists()


def _sanitize(text):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))


def trace_label(ep_dir):
    """Mirror RunMain.traceLabel: sanitized '<parent>_<episode>'."""
    p = Path(ep_dir).resolve()
    ep = p.name or "ep"
    par = p.parent.name or "trace"
    return _sanitize(f"{par}_{ep}")


def _controller_def(label):
    for cdef in list(CONTROLLERS) + list(PARETO_CONTROLLERS):
        if cdef[0] == label:
            return cdef
    raise KeyError(label)


def _episode_dirs(actual_dir, limit_eps):
    eps = sorted(str(p) for p in (TRACES / actual_dir).glob("ep*") if p.is_dir())
    if limit_eps is not None:
        eps = eps[:int(limit_eps)]
    return eps


def _append_jobs(jobs, cdef, seeds, condition, split_label, actual_dir,
                 variant, cond_props, limit_eps):
    label, key, props_t, _seed_labels = cdef
    for seed in seeds:
        ctrl_props = [p.format(ROOT=str(ROOT), seed=seed) for p in props_t]
        for ep in _episode_dirs(actual_dir, limit_eps):
            jobs.append({
                "label": label, "java_key": key, "props": ctrl_props,
                "jvm_props": list(cond_props) + list(ctrl_props),
                "cond_props": list(cond_props),
                "seed_label": str(seed), "sim_seed": 0, "condition": condition,
                "split": split_label, "ep_dir": ep,
                "episode_id": f"{split_label}/{Path(ep).name}",
                "variant": variant or "",
            })


def _wanted_set(controllers_wanted):
    if not controllers_wanted:
        return None
    return {x.strip() for x in controllers_wanted.split(",") if x.strip()}


def build_jobs(splits, conditions, controllers_wanted, pareto, seeds_mlp, limit_eps,
               trim_weak_heavy=True, trim_dominated=True):
    """Step-1 / pareto job list (variant "" for every job)."""
    wanted = _wanted_set(controllers_wanted)
    ctrl_defs = list(CONTROLLERS) + (list(PARETO_CONTROLLERS) if pareto else [])
    split_list = list(splits)
    if pareto:
        for s in PARETO_SPLITS:
            if s not in split_list:
                split_list.append(s)
    pareto_labels = {"fresh_mlp", "backfill_mlp"}
    jobs = []
    for cdef in ctrl_defs:
        label = cdef[0]
        if wanted is not None and label not in wanted:
            continue
        if trim_dominated and label in DOMINATED_LABELS:
            continue
        seeds = seeds_mlp if label == "param_edge_mlp" else cdef[3]
        for cond in conditions:
            cond_props = cond_b_props() if cond == "B" else []
            for split in split_list:
                if label in pareto_labels and split not in PARETO_SPLITS:
                    continue
                if label not in pareto_labels and pareto \
                        and split in PARETO_SPLITS and split not in splits:
                    continue
                if trim_weak_heavy and label in TRIM_WEAK_HEAVY_LABELS \
                        and any(m in split for m in HEAVY_SPLIT_MARKERS):
                    continue
                _append_jobs(jobs, cdef, seeds, cond, split, split, "",
                             cond_props, limit_eps)
    return jobs


def build_sweep_jobs(sweep, seeds_mlp, controllers_wanted, limit_eps):
    """Stress-sweep job lists 2a/2b/2c (see module docstring for dedupe)."""
    wanted = _wanted_set(controllers_wanted)
    defs = []
    for label in SWEEP_CONTROLLER_LABELS:
        if wanted is not None and label not in wanted:
            continue
        defs.append(_controller_def(label))
    jobs = []
    if sweep in ("2a", "2b"):
        test_n6 = ["v35_test_N6_derated", "v35_test_N6_faulty"]
        if sweep == "2a":
            # (variant, delayTicks, lossPct, lagPct); delay3/loss2/lag0 == base
            variants = [
                ("base", 3, 2, 0),
                ("delay0", 0, 2, 0),
                ("delay100", 1, 2, 0),
                ("delay500", 5, 2, 0),
                ("loss0", 3, 0, 0),
                ("loss5", 3, 5, 0),
                ("lag30", 3, 2, 30),
                ("lag50", 3, 2, 50),
            ]
            for cdef in defs:
                seeds = seeds_mlp if cdef[0] == "param_edge_mlp" else cdef[3]
                for split in test_n6:
                    for var, delay, loss, lag in variants:
                        _append_jobs(jobs, cdef, seeds, "B", split, split, var,
                                     cond_b_props(delay, loss, 2000, lag,
                                                  2 if lag > 0 else 0),
                                     limit_eps)
        else:
            for cdef in defs:
                seeds = seeds_mlp if cdef[0] == "param_edge_mlp" else cdef[3]
                for split in test_n6:
                    for buf in (500, 1000, 2000, 4000, 0):
                        _append_jobs(jobs, cdef, seeds, "B", split, split,
                                     f"buf{buf}",
                                     cond_b_props(3, 2, buf), limit_eps)
    else:  # 2c
        for cdef in defs:
            seeds = seeds_mlp if cdef[0] == "param_edge_mlp" else cdef[3]
            for split_label, actual_dir, timescale in SWEEP_2C_SPLITS:
                for cond in ("A", "B"):
                    _append_jobs(jobs, cdef, seeds, cond, split_label,
                                 actual_dir, timescale,
                                 cond_b_props() if cond == "B" else [],
                                 limit_eps)
    return jobs


def job_pk(job):
    return (job["split"], job["condition"], job["episode_id"], job["label"],
            job["seed_label"], job.get("variant") or "")


def jobs_run_name(job):
    return (f"run_{_sanitize(job['split'])}_{Path(job['ep_dir']).name}"
            f"_{job['condition']}_{job['label']}_{job['seed_label']}")


def jobs_out_dir(job):
    variant = _sanitize(job.get("variant") or "base")
    return JAVA_OUT_ROOT / "jobs" / job["split"] / variant / job["condition"]


def jobs_summary_path(job, out_dir):
    return Path(out_dir) / f"{jobs_run_name(job)}_run.csv"


def _jobs_group_key(job):
    return (job["split"], job["condition"], job.get("variant") or "",
            tuple(job.get("cond_props") or []), _has_capacity(job["ep_dir"]))


def group_jobs_chunks(jobs, chunk_jobs=12, max_eps=3):
    """Jobs-mode chunking: within (split, cond, variant+cond-props, capacity)
    groups, take consecutive episode dirs (at most max_eps) accumulating whole
    per-episode job sets until adding another episode would exceed chunk_jobs
    (jobs per chunk).  Light/heavy splits never mix (split is in the key)."""
    chunk_jobs = max(1, int(chunk_jobs))
    groups = {}
    for job in jobs:
        groups.setdefault(_jobs_group_key(job), []).append(job)
    chunks = []
    for group in groups.values():
        by_ep = {}
        for job in group:
            by_ep.setdefault(job["ep_dir"], []).append(job)
        cur = []
        cur_eps = 0
        for ep_dir in sorted(by_ep):
            ep_jobs = sorted(by_ep[ep_dir],
                             key=lambda j: (j["label"], str(j["seed_label"])))
            if cur and (cur_eps >= int(max_eps)
                        or len(cur) + len(ep_jobs) > chunk_jobs):
                chunks.append(cur)
                cur = []
                cur_eps = 0
            cur.extend(ep_jobs)
            cur_eps += 1
        if cur:
            chunks.append(cur)
    return chunks


def jobs_tsv_lines(chunk, out_dir):
    lines = []
    for job in chunk:
        label = job["label"]
        json_path = ""
        rb = bo = ba = dpp_bo = dpp_ba = ""
        if label == "param_edge_mlp":
            json_path = str(ROOT / "models" / f"param_edge_balanced_s{job['seed_label']}.json")
        elif label == "fresh_mlp":
            json_path = str(ROOT / "models" / f"param_edge_fresh_s{job['seed_label']}.json")
        elif label == "backfill_mlp":
            json_path = str(ROOT / "models" / f"param_edge_backfill_s{job['seed_label']}.json")
        elif label == "fixed_c2":
            rb, bo, ba = "0.2", "0", "0.75"
        elif label == "dpp_c2":
            dpp_bo, dpp_ba = "0", "0.75"
        fields = [str(Path(job["ep_dir"]).resolve()), job["java_key"],
                  str(job["sim_seed"]), str(out_dir), jobs_run_name(job),
                  json_path, rb, bo, ba, dpp_bo, dpp_ba]
        lines.append("\t".join(fields))
    return lines


def jobs_command(chunk, out_dir, jobs_file, jvm_opts=None, batch_max_jobs=None):
    first = chunk[0]
    cmd = _jvm_cmd_prefix(jvm_opts)
    cmd.append("-Dbackfill.disableTickCsv=true")
    cmd.append(f"-Dbackfill.batchMaxJobs={max(int(batch_max_jobs or 0), len(chunk))}")
    if all(_has_capacity(j["ep_dir"]) for j in chunk):
        cmd.append("-Dbackfill.capacityMode=TRACE")
    cmd += [f"-Dbackfill.{p}" for p in (first.get("cond_props") or [])]
    cmd += ["-cp", java_classpath(), "backfill.run.BatchRunMain",
            "--jobs", str(jobs_file)]
    return cmd

def batch_out_dir(job):
    variant = _sanitize(job.get("variant") or "base")
    return (JAVA_OUT_ROOT / "batch" / job["split"] / variant
            / job["condition"] / f"{job['label']}_{job['seed_label']}")


def batch_output_paths(job, out_dir):
    sub = Path(out_dir) / trace_label(job["ep_dir"])
    prefix = sub / f"run_trace_s{job['sim_seed']}_{job['java_key']}"
    return Path(str(prefix) + "_run.csv"), Path(str(prefix) + "_tick.csv")


def _positional_group_key(job):
    return (job["split"], job["condition"], job.get("variant") or "",
            tuple(job.get("cond_props") or []), job["label"], job["java_key"],
            job["seed_label"], tuple(job.get("props") or []),
            _has_capacity(job["ep_dir"]))


def group_positional_chunks(jobs, chunk_eps=12):
    """Positional chunking: group by (split, cond, variant props,
    controller-config), sort by episode order, slice into chunks of at most
    chunk_eps EPISODES of the same controller-config per BatchRunMain call."""
    chunk_eps = max(1, int(chunk_eps))
    groups = {}
    for job in jobs:
        groups.setdefault(_positional_group_key(job), []).append(job)
    chunks = []
    for group in groups.values():
        ordered = sorted(group, key=lambda j: j["ep_dir"])
        for i in range(0, len(ordered), chunk_eps):
            chunks.append(ordered[i:i + chunk_eps])
    return chunks


def positional_command(chunk, out_dir, jvm_opts=None):
    first = chunk[0]
    cmd = _jvm_cmd_prefix(jvm_opts)
    cmd.append("-Dbackfill.disableTickCsv=true")
    if all(_has_capacity(j["ep_dir"]) for j in chunk):
        cmd.append("-Dbackfill.capacityMode=TRACE")
    cmd += [f"-Dbackfill.{p}" for p in (first.get("jvm_props") or [])]
    cmd += ["-cp", java_classpath(), "backfill.run.BatchRunMain",
            str(out_dir), first["java_key"], str(first["sim_seed"])]
    cmd += [str(Path(j["ep_dir"]).resolve()) for j in chunk]
    return cmd

def _jvm_cmd_prefix(jvm_opts=None):
    cmd = [java_exe()]
    cmd += ((jvm_opts or os.environ.get("BACKFILL_JVM") or "-Xmx4g")).split()
    return cmd


def java_command(job, out_dir, run_name, jvm_opts=None):
    ep_abs = str(Path(job["ep_dir"]).resolve())
    cmd = _jvm_cmd_prefix(jvm_opts)
    cmd.append(f"-Dbackfill.traceDir={ep_abs}")
    if _has_capacity(job["ep_dir"]):
        cmd.append("-Dbackfill.capacityMode=TRACE")
    cmd += [f"-Dbackfill.{p}" for p in job["jvm_props"]]
    cmd += ["-cp", java_classpath(), "backfill.run.RunMain", job["java_key"], "trace",
            str(job["sim_seed"]), str(out_dir), run_name, ep_abs]
    return cmd


def parse_summary(run_csv):
    with open(run_csv, newline="") as f:
        row = next(csv.DictReader(f))
    gen_new = _f(row, "genNew", 0.0); gen_back = _f(row, "genBack", 0.0)
    deliv_new = _f(row, "delivNew", 0.0); deliv_back = _f(row, "delivBack", 0.0)
    generated = gen_new + gen_back
    delivered = deliv_new + deliv_back
    dropped = _f(row, "droppedNew", 0.0) + _f(row, "droppedBack", 0.0)
    # queued from left counts when present; inFlight absent in Java summary ->
    # derived residual generated-delivered-dropped-queued (documented), which
    # makes conservation_err identically 0 on this path.
    if "leftNew" in row or "leftBack" in row:
        queued = _f(row, "leftNew", 0.0) + _f(row, "leftBack", 0.0)
    else:
        queued = float("nan")
    if "inFlight" in row or "inflight" in row:
        in_flight = _f(row, "inFlight", _f(row, "inflight", float("nan")))
    else:
        in_flight = generated - delivered - dropped - queued
    conservation_err = generated - (delivered + queued + in_flight + dropped)
    # Pillars from component metrics (Java emits no pillar columns).
    back_deliv = (deliv_back / max(1.0, gen_back)) if gen_back else 1.0
    fresh_src = _f(row, "freshSloMissRate", 0.0)
    fresh_p = _f(row, "newDelayMean", 0.0) / 0.5 + _f(row, "newDelayP95", 0.0) / 2.0 + 25.0 * fresh_src
    back_p = _f(row, "backDelayMean", 0.0) / 30.0 + _f(row, "backDelayP95", 0.0) / 60.0 + _f(row, "drainMean", 0.0) / 30.0
    plr_off = _f(row, "plrOffline", 0.0); plr_on = _f(row, "plrOnline", 0.0)
    off_p = 150.0 * plr_off; on_p = 150.0 * plr_on
    undel_p = 50.0 * (1.0 - back_deliv)
    sla_v3 = _f(row, "slaV3", float("nan"))
    if math.isnan(sla_v3):
        sla_v3 = fresh_p + back_p + off_p + on_p + undel_p
    sla_ctrl = _f(row, "slaV3Controllable", float("nan"))
    if math.isnan(sla_ctrl):
        sla_ctrl = sla_v3 - 150.0 * plr_off
    return {
        "slaV3": sla_v3, "freshPillar": fresh_p, "backPillar": back_p,
        "plrOfflinePillar": off_p, "plrOnlinePillar": on_p,
        "undeliveredPillar": undel_p, "slaV3Controllable": sla_ctrl,
        "freshSloMissRate": fresh_src,
        "newDelayMean": _f(row, "newDelayMean"), "newDelayP95": _f(row, "newDelayP95"),
        "backDelayMean": _f(row, "backDelayMean"), "backDelayP95": _f(row, "backDelayP95"),
        "drainMean": _f(row, "drainMean"),
        "plr": _f(row, "plr", (dropped / generated) if generated else 0.0),
        "plrOffline": plr_off, "plrOnline": plr_on,
        "goodput": _f(row, "goodput", (delivered / generated) if generated else 0.0),
        "backDelivered": back_deliv, "backlogPeak": _f(row, "backlogPeak"),
        "generated": generated, "delivered": delivered, "queued": queued,
        "inFlight": in_flight, "dropped": dropped,
        "conservation_err": conservation_err,
    }


def _load_capacity(ep_dir):
    """Return {tick: eff_tokens}, or None when capacity.csv is absent/unusable
    (aggregate_ticks then falls back to the granted-sum proxy, flagged)."""
    path = Path(ep_dir) / "capacity.csv"
    if not path.exists():
        return None
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "eff_tokens" not in reader.fieldnames:
                return None
            out = {}
            for row in reader:
                tk = _f(row, "tick")
                if math.isfinite(tk):
                    out[int(round(tk))] = _f(row, "eff_tokens")
            return out
    except OSError:
        return None


def aggregate_ticks(ep_dir, tick_csv):
    """Stream a Java _tick.csv into per-regime counts/backlog/act means.

    Regime semantics mirror eval_sweep.regime_at at tick resolution:
    brownout iff eff_tokens(tick)<60 (capacity.csv; granted-sum fallback when
    absent); storm iff some edge up-transitioned within the last 5.0 s and
    that edge's current back backlog is >0; compound = both; else normal.
    """
    out = {}
    for r in REGIMES:
        out[f"ticks_{r}"] = 0
        out[f"backlog_mean_{r}"] = float("nan")
        for a in ("rb", "bo", "ba"):
            out[f"act_{a}_mean_{r}"] = float("nan")
    if tick_csv is None or not Path(tick_csv).exists():
        return out
    cap = _load_capacity(ep_dir)
    stats = {r: {"count": 0, "back_sum": 0.0, "back_n": 0,
                 "act_sum": {"act_rb": 0.0, "act_bo": 0.0, "act_ba": 0.0},
                 "act_n": {"act_rb": 0, "act_bo": 0, "act_ba": 0}}
             for r in REGIMES}
    act_cols = ("act_rb", "act_bo", "act_ba")
    with open(tick_csv, newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        act_present = {c: c in fields for c in act_cols}
        up_cols = []
        for fn in fields:
            m = re.fullmatch(r"e(\d+)_up", fn or "")
            if m:
                up_cols.append((int(m.group(1)), fn))
        up_cols.sort()
        prev_up = {}
        last_up = {}
        for row_idx, row in enumerate(reader):
            t_raw = _f(row, "t")
            t = t_raw if math.isfinite(t_raw) else _EPS + row_idx * _DT
            tick_idx = max(0, int(round((t - _EPS) / _DT)))
            ups = {}
            backs = {}
            for e, col in up_cols:
                ups[e] = _f(row, col, 0.0) > 0.5
                backs[e] = _f(row, f"e{e}_back", 0.0)
            for e, is_up in ups.items():
                if prev_up.get(e, is_up) is False and is_up:
                    last_up[e] = t
            storm = any(
                e in last_up and 0.0 <= t - last_up[e] <= _STORM_WINDOW_S
                and backs.get(e, 0.0) > 0
                for e in ups)
            prev_up = dict(ups)
            if cap is not None:
                eff = cap.get(tick_idx, float("nan"))
                brown = math.isfinite(eff) and eff < 60
            else:
                # capacity.csv absent: granted-sum proxy fallback (flagged in
                # the module docstring; not capacity-faithful).
                brown = (_f(row, "grantedNew", 0.0)
                         + _f(row, "grantedBack", 0.0)) < 60
            if storm and brown:
                regime = "compound"
            elif storm:
                regime = "reconnect_storm"
            elif brown:
                regime = "dc_brownout"
            else:
                regime = "normal"
            st = stats[regime]
            st["count"] += 1
            backlog = _f(row, "backlogTot")
            if math.isfinite(backlog):
                st["back_sum"] += backlog
                st["back_n"] += 1
            for c in act_cols:
                if act_present[c]:
                    v = _f(row, c)
                    if math.isfinite(v):
                        st["act_sum"][c] += v
                        st["act_n"][c] += 1
    for r in REGIMES:
        st = stats[r]
        out[f"ticks_{r}"] = int(st["count"])
        if st["back_n"]:
            out[f"backlog_mean_{r}"] = st["back_sum"] / st["back_n"]
        for a, c in (("rb", "act_rb"), ("bo", "act_bo"), ("ba", "act_ba")):
            if st["act_n"][c]:
                out[f"act_{a}_mean_{r}"] = st["act_sum"][c] / st["act_n"][c]
    return out


def _free_ram_gb():
    try:
        import psutil
        return float(psutil.virtual_memory().available) / (1024 ** 3)
    except Exception:
        pass
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return float(st.ullAvailPhys) / (1024 ** 3)
    except Exception:
        pass
    return 8.0


def _auto_workers(job_class, free_gb, xmx_gb=2.0):
    budget = 0.7 * float(free_gb)
    if job_class == "heavy":
        w = min(3, max(2, int(budget / 2.5)))
    else:
        w = min(4, max(2, int(budget / 2.0)))
    # Guard: W * heap <= 0.7 * freeRAM (denominator = actual heap, min 2g).
    denom = max(2.0, float(xmx_gb or 2.0))
    ram_cap = int(budget // denom)
    if ram_cap >= 1:
        w = min(w, ram_cap)
    return max(1, w)


def _heap_gb_from_opts(jvm_opts):
    m = re.search(r"-Xmx\s*(\d+(?:\.\d+)?)\s*([gGmMkK]?)", jvm_opts or "")
    if not m:
        return 2.0
    v = float(m.group(1))
    unit = (m.group(2) or "m").lower()
    if unit == "g":
        return v
    if unit == "k":
        return v / (1024.0 * 1024.0)
    return v / 1024.0


def _job_class(job):
    hay = f"{job.get('split', '')} {job.get('ep_dir', '')}".lower()
    return "heavy" if any(m.lower() in hay for m in HEAVY_SPLIT_MARKERS) else "light"


def _resolved_jvm_opts(job_class, xmx_light=None, xmx_heavy=None, env_jvm=None):
    """CLI --xmx-* wins, then $BACKFILL_JVM, then the per-class default.
    Heap values may be given as '1200m'/'2g' or '-Xmx1200m'/'-Xmx2g'."""
    def _tok(v):
        v = str(v).strip()
        return v if v.startswith("-Xmx") else f"-Xmx{v}"
    if job_class == "light" and xmx_light:
        return _tok(xmx_light)
    if job_class == "heavy" and xmx_heavy:
        return _tok(xmx_heavy)
    if env_jvm:
        return env_jvm
    return "-Xmx2g"


def _jobs_jvm_opts(job_class, xmx_light=None, xmx_heavy=None, env_jvm=None):
    """Jobs-mode JVM opts: resolved heap + ParallelGC flags (always added
    in jobs mode unless already present in a $BACKFILL_JVM value)."""
    base = _resolved_jvm_opts(job_class, xmx_light, xmx_heavy, env_jvm)
    parts = base.split() if base else []
    for flag in ("-XX:+UseParallelGC", "-XX:ParallelGCThreads=2"):
        if flag.split("=")[0] not in base:
            parts.append(flag)
    return " ".join(parts)


def _ep_timeout_for(job, base_s):
    return float(base_s) * max(1.0, _num_edges(job["ep_dir"]) / 6.0)


def _norm_regime(name):
    r = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return _REGIME_ALIASES.get(r, r)


def _summary_regime_aggs(row):
    """Map Java summary regime aggregate columns to output tick fields.
    Returns (aggs, has_all) where has_all requires every TICK_FIELDS entry
    (ticks + backlog means + act means for all 4 regimes)."""
    aggs = {}
    for col, val in (row or {}).items():
        if col is None:
            continue
        key = str(col).strip().lower()
        field = None
        m = re.match(r"regime_ticks_(.+)$", key)
        if m:
            field = f"ticks_{_norm_regime(m.group(1))}"
        if field is None:
            m = re.match(r"regime_backlog_mean_(.+)$", key)
            if m:
                field = f"backlog_mean_{_norm_regime(m.group(1))}"
        if field is None:
            m = re.match(r"regime_act_(rb|bo|ba)_mean_(.+)$", key)
            if m:
                field = f"act_{m.group(1)}_mean_{_norm_regime(m.group(2))}"
        if field is None:
            m = re.match(r"regime_(.+)_ticks$", key)
            if m:
                field = f"ticks_{_norm_regime(m.group(1))}"
        if field is None:
            m = re.match(r"regime_(.+)_backlog_mean$", key)
            if m:
                field = f"backlog_mean_{_norm_regime(m.group(1))}"
        if field is None:
            m = re.match(r"regime_(.+)_act_(rb|bo|ba)_mean$", key)
            if m:
                field = f"act_{m.group(2)}_mean_{_norm_regime(m.group(1))}"
        if field is not None and field in TICK_FIELDS:
            try:
                aggs[field] = float(val)
            except (TypeError, ValueError):
                aggs[field] = float("nan")
    has_all = all(f in aggs for f in TICK_FIELDS)
    return aggs, has_all


def _parse_summary_full(run_csv):
    parsed = parse_summary(run_csv)
    with open(run_csv, newline="") as f:
        row = next(csv.DictReader(f))
    aggs, has_all = _summary_regime_aggs(row)
    parsed.update(aggs)
    return parsed, has_all


def _process_outputs_jobs(job, summary_csv):
    """Batch (positional/jobs) fast path: regime/action columns come ONLY
    from the Java summary aggregates (all 20 required); tick CSVs are
    disabled in batch modes and never parsed.  Missing aggregates ->
    raise (no row written)."""
    parsed, has_all = _parse_summary_full(summary_csv)
    if not has_all:
        raise ValueError("summary missing regime aggregate columns "
                         "(jobs-mode fast path requires all regime_* aggs)")
    return parsed

def _process_outputs(job, summary_csv, tick_csv, keep_ticks):
    """Worker-side legacy (--batch off): parse the Java summary and ALWAYS
    aggregate regime/action fields from the _tick.csv.  The tick file is
    deleted after aggregation unless keep_ticks.  A missing tick file means
    the episode is not worker-confirmed complete -> raises."""
    if tick_csv is None or not Path(tick_csv).exists():
        raise FileNotFoundError(f"missing tick csv {tick_csv}")
    parsed = parse_summary(summary_csv)
    parsed.update(aggregate_ticks(job["ep_dir"], tick_csv))
    if not keep_ticks:
        Path(tick_csv).unlink(missing_ok=True)
    return parsed

def _read_log_tail(log_path, max_lines=15):
    try:
        lines = []
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                lines.append(line.rstrip("\r\n"))
                if len(lines) > max_lines:
                    lines.pop(0)
        return " | ".join(lines).strip()[-2000:]
    except OSError:
        return ""


def _kill_process_tree(proc):
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=30)
            except Exception:
                proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_java(cmd, timeout_s, log_path=None):
    """Run a Java subprocess with stdout+stderr redirected to a per-chunk
    log FILE (never captured in memory, so verbose JVM output cannot wedged
    on a full OS buffer).  Hard timeout kills the whole process group/tree,
    after which completed summary files remain parseable by the caller.
    Returns (fail_reason_or_None, returncode); fail reasons carry the log
    path and its last ~15 lines."""
    if log_path is None:
        log_path = ROOT / "results" / "p5a" / "java_runs" / "logs" / "java.log"
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    popen_kwargs = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True
    timed_out = False
    rc = None
    spawn_exc = None
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=lf,
                                    stderr=subprocess.STDOUT, **popen_kwargs)
            try:
                rc = proc.wait(timeout=float(timeout_s))
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_process_tree(proc)
                try:
                    rc = proc.wait(timeout=30)
                except Exception:
                    rc = proc.poll()
    except OSError as exc:
        spawn_exc = exc
    tail = _read_log_tail(log_path)
    if spawn_exc is not None:
        return f"spawn failed: {spawn_exc} log={log_path} tail: {tail}", None
    if timed_out:
        return (f"timeout {float(timeout_s):.0f}s log={log_path} "
                f"tail: {tail}"), rc
    if rc != 0:
        return f"java rc={rc} log={log_path} tail: {tail}", rc
    return None, rc

def _execute_unit_worker(payload):
    """ProcessPool worker: run one jobs-mode chunk (batch) or one RunMain job
    (single) and return ONLY worker-confirmed completed episodes' rows.
    Unfinished episodes are returned in the separate failures list (the
    parent logs them to stderr and writes NO row for them, so resume dedup
    is never poisoned by FAIL/NaN rows).  Episodes already completed inside
    a chunk whose JVM later fails/times out still have summary files on
    disk (stale summaries are deleted pre-run) and are parsed+returned.
    Workers never write the shared results CSV."""
    jobs = payload["jobs"]
    base = float(payload["timeout_base"])
    keep_ticks = bool(payload["keep_ticks"])
    jvm_opts = payload.get("jvm_opts")
    rows = []
    failures = []
    if payload["mode"] == "jobs":
        out_dir = Path(payload["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs_file = Path(payload["jobs_file"])
        jobs_file.parent.mkdir(parents=True, exist_ok=True)
        for job in jobs:
            jobs_summary_path(job, out_dir).unlink(missing_ok=True)
        jobs_file.write_text(
            "\n".join(jobs_tsv_lines(jobs, out_dir)) + "\n", encoding="utf-8")
        cmd = jobs_command(jobs, out_dir, jobs_file, jvm_opts,
                           payload.get("chunk_size"))
        timeout_s = sum(_ep_timeout_for(j, base) for j in jobs)
        t0 = time.time()
        try:
            fail, _rc = _run_java(cmd, timeout_s, payload.get("log_file"))
        finally:
            jobs_file.unlink(missing_ok=True)
        wall_total = time.time() - t0
        wall_ep = wall_total / max(1, len(jobs))
        for job in jobs:
            s_csv = jobs_summary_path(job, out_dir)
            if s_csv.exists():
                try:
                    parsed = _process_outputs_jobs(job, s_csv)
                    rows.append({"job": job, "parsed": parsed,
                                 "wall_s": wall_ep})
                except Exception as exc:
                    failures.append({"job": job,
                                     "reason": f"parse failed: {exc}"})
            else:
                failures.append({"job": job,
                                 "reason": fail or "missing jobs summary csv"})
    elif payload["mode"] == "positional":
        out_dir = Path(payload["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        for job in jobs:
            s_csv0, _t_csv0 = batch_output_paths(job, out_dir)
            s_csv0.unlink(missing_ok=True)
        cmd = positional_command(jobs, out_dir, jvm_opts)
        timeout_s = sum(_ep_timeout_for(j, base) for j in jobs)
        t0 = time.time()
        fail, _rc = _run_java(cmd, timeout_s, payload.get("log_file"))
        wall_total = time.time() - t0
        wall_ep = wall_total / max(1, len(jobs))
        for job in jobs:
            s_csv, _t_csv = batch_output_paths(job, out_dir)
            if s_csv.exists():
                try:
                    parsed = _process_outputs_jobs(job, s_csv)
                    rows.append({"job": job, "parsed": parsed,
                                 "wall_s": wall_ep})
                except Exception as exc:
                    failures.append({"job": job,
                                     "reason": f"parse failed: {exc}"})
            else:
                failures.append({"job": job,
                                 "reason": fail or "missing positional summary csv"})
    else:
        for job in jobs:
            out_dir = single_out_dir(job)
            out_dir.mkdir(parents=True, exist_ok=True)
            run_name = single_run_name(job)
            s_csv = out_dir / f"{run_name}_run.csv"
            t_csv = out_dir / f"{run_name}_tick.csv"
            s_csv.unlink(missing_ok=True)
            t_csv.unlink(missing_ok=True)
            cmd = java_command(job, out_dir, run_name, jvm_opts)
            t0 = time.time()
            fail, _rc = _run_java(cmd, _ep_timeout_for(job, base),
                              payload.get("log_file"))
            wall = time.time() - t0
            if fail is None and s_csv.exists():
                try:
                    parsed = _process_outputs(job, s_csv, t_csv, keep_ticks)
                    rows.append({"job": job, "parsed": parsed,
                                 "wall_s": wall})
                except Exception as exc:
                    failures.append({"job": job,
                                     "reason": f"parse failed: {exc}"})
            else:
                failures.append({"job": job,
                                 "reason": fail or "missing summary csv"})
    return {"rows": rows, "failures": failures}
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--force-new", action="store_true",
                    help="truncate existing --out instead of aborting/resuming")
    ap.add_argument("--out", default=None,
                    help="output CSV (default results/p5a/test_results.csv, "
                         "or sweep<s>.csv in sweep mode)")
    ap.add_argument("--splits", default=",".join(DEFAULT_SPLITS))
    ap.add_argument("--conditions", default="A,B")
    ap.add_argument("--controllers", default=None,
                    help="comma label list (default all controllers; in sweep "
                         "mode filters the sweep core set)")
    ap.add_argument("--seeds", default="101,202,303,404,505",
                    help="param_edge_mlp model seeds (comma list)")
    ap.add_argument("--pareto", action="store_true",
                    help="add fresh/backfill Pareto controllers (ignored with --sweep)")
    ap.add_argument("--sweep", choices=["2a", "2b", "2c"], default=None)
    ap.add_argument("--batch", nargs="?", const="on", default="on",
                    choices=["on", "off"],
                    help="on (default): BatchRunMain; off: per-episode RunMain")
    ap.add_argument("--jobs-mode", action="store_true",
                    help="opt-in ep-grouped TSV jobs mode (default: positional BatchRunMain)")
    ap.add_argument("--chunk-size", type=int, default=12,
                    help="positional: EPISODES/JVM chunk; jobs-mode: JOBS/chunk (max 3 eps)")
    ap.add_argument("--keep-ticks", action="store_true",
                    help="do not delete per-episode _tick.csv after aggregation")
    ap.add_argument("--limit-eps-per-split", type=int, default=None)
    ap.add_argument("--timeout-per-ep-base", type=float, default=300.0,
                    help="seconds at N=6 per episode; chunk timeout sums the "
                         "per-episode scaled values")
    ap.add_argument("--workers", type=int, default=0,
                    help="ProcessPool workers per class (0=RAM-auto)")
    ap.add_argument("--xmx-light", default=None, help="JVM -Xmx for light chunks")
    ap.add_argument("--xmx-heavy", default=None, help="JVM -Xmx for heavy chunks")
    ap.add_argument("--no-trim-weak-heavy", action="store_true",
                    help="disable skipping newfirst/drr/rl_50 on test_N64/test_N100")
    ap.add_argument("--include-dominated", action="store_true",
                    help="schedule dominated controllers (dpp/newfirst/drr/rl_50/rl_75)")
    ap.add_argument("--stall-seconds", type=float, default=300.0,
                    help="abort if 0 new rows for this many seconds")
    ap.add_argument("--probe-rows", type=int, default=None,
                    help="process at most N new rows, clean shutdown, print s/row")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if int(args.chunk_size) <= 0:
        ap.error("--chunk-size must be > 0")
    if int(args.workers) < 0:
        ap.error("--workers must be >= 0 (0=auto)")
    if float(args.stall_seconds) <= 0:
        ap.error("--stall-seconds must be > 0")
    if args.probe_rows is not None and int(args.probe_rows) <= 0:
        ap.error("--probe-rows must be > 0")

    batch_on = (args.batch == "on")
    jobs_mode = bool(batch_on and args.jobs_mode)
    trim_enabled = not bool(args.no_trim_weak_heavy)
    dominated_enabled = not bool(args.include_dominated)
    env_jvm = os.environ.get("BACKFILL_JVM")
    if args.out:
        out_path = Path(args.out)
    elif args.sweep:
        out_path = ROOT / "results" / "p5a" / f"sweep{args.sweep}.csv"
    else:
        out_path = ROOT / "results" / "p5a" / "test_results.csv"

    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    seeds_mlp = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.sweep:
        jobs = build_sweep_jobs(args.sweep, seeds_mlp, args.controllers,
                                args.limit_eps_per_split)
    else:
        jobs = build_jobs(splits, conditions, args.controllers, args.pareto,
                          seeds_mlp, args.limit_eps_per_split,
                          trim_weak_heavy=trim_enabled,
                          trim_dominated=dominated_enabled)
    print(f"[p5a] trim-weak-heavy {'ON' if trim_enabled else 'OFF'}: "
          f"skipping newfirst/drr/rl_50 on test_N64/test_N100 splits"
          f"{'' if trim_enabled else ' (disabled by --no-trim-weak-heavy)'}",
          flush=True)
    if args.sweep:
        print("[p5a] trim-dominated OFF for sweep mode (core sets unchanged)",
              flush=True)
    elif dominated_enabled:
        _full_len = len(build_jobs(splits, conditions, args.controllers,
                                   args.pareto, seeds_mlp,
                                   args.limit_eps_per_split,
                                   trim_weak_heavy=trim_enabled,
                                   trim_dominated=False))
        print(f"[p5a] trim-dominated ON: skipping dpp,newfirst,drr,rl_50,rl_75 "
              f"on all splits ({_full_len - len(jobs)} rows not scheduled; "
              f"completed rows untouched)", flush=True)
    else:
        print("[p5a] trim-dominated OFF (--include-dominated)", flush=True)
    planned_splits = sorted({j["split"] for j in jobs})
    planned_conditions = sorted({j["condition"] for j in jobs})
    chunks = (group_jobs_chunks(jobs, args.chunk_size) if jobs_mode
              else group_positional_chunks(jobs, args.chunk_size)) if batch_on \
        else [[j] for j in jobs]
    print(f"[p5a] planned runs={len(jobs)} chunks={len(chunks)} "
          f"mode={('jobs' if jobs_mode else 'positional') if batch_on else 'single'} sweep={args.sweep or '-'} "
          f"splits={planned_splits} conditions={planned_conditions} "
          f"chunk_size={args.chunk_size} workers={args.workers or 'auto'} "
          f"probe_rows={args.probe_rows or '-'} out={out_path}", flush=True)
    if args.dry_run:
        print("[p5a] dry-run matrix (label cond variant):", flush=True)
        cnt = Counter((j["label"], j["condition"], j.get("variant") or "base")
                      for j in jobs)
        for (label, cond, var), c in sorted(cnt.items()):
            print(f"  {label} cond={cond} variant={var}: {c} episodes", flush=True)
        if batch_on and jobs_mode:
            for _ci, chunk in enumerate(chunks[:5]):
                opts = _jobs_jvm_opts(_job_class(chunk[0]), args.xmx_light,
                                       args.xmx_heavy, env_jvm)
                _od = jobs_out_dir(chunk[0])
                print("[p5a] CMD(" + " ".join(jobs_command(
                    chunk, _od, _od / f"jobs_{_ci:05d}.tsv", opts,
                    args.chunk_size)) + ")",
                    flush=True)
        elif batch_on:
            for chunk in chunks[:5]:
                opts = _jobs_jvm_opts(_job_class(chunk[0]), args.xmx_light,
                                       args.xmx_heavy, env_jvm)
                _od = batch_out_dir(chunk[0])
                print("[p5a] CMD(" + " ".join(positional_command(
                    chunk, _od, opts)) + ")", flush=True)
        else:
            for job in jobs[:5]:
                opts = _resolved_jvm_opts(_job_class(job), args.xmx_light,
                                           args.xmx_heavy, env_jvm)
                print("[p5a] CMD(" + " ".join(
                    java_command(job, single_out_dir(job), single_run_name(job), opts))
                    + ")", flush=True)
        print("[p5a] dry-run: no execution", flush=True)
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.force_new and out_path.exists():
        out_path.unlink()
        print(f"[p5a] --force-new: truncated {out_path}", flush=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, newline="") as _f:
            existing_fields = list(csv.DictReader(_f).fieldnames or [])
        if existing_fields != OUT_FIELDS:
            print(f"[p5a] ABORT existing output schema mismatch in {out_path}: "
                  f"expected {OUT_FIELDS} got {existing_fields}. "
                  f"Use --force-new to replace it.", flush=True)
            sys.exit(2)
    done_keys = set()
    if args.resume and out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, newline="") as _f:
            for _r in csv.DictReader(_f):
                done_keys.add((_r.get("split"), _r.get("condition"),
                               _r.get("episode_id"), _r.get("controller"),
                               _r.get("seed"), _r.get("variant") or ""))
        print(f"[p5a] resume: {len(done_keys)} rows already done", flush=True)
    pending = []
    skipped = 0
    for job in jobs:
        if job_pk(job) in done_keys:
            skipped += 1
        else:
            pending.append(job)
    exec_jobs = pending[:int(args.probe_rows)] if args.probe_rows else pending
    free_gb = _free_ram_gb()
    # Probe: spread the (at most N) probe rows across workers by shrinking
    # the effective chunk size (never above --chunk-size), so a 20-row probe
    # still exercises multiple worker processes.
    probe_chunk_size = int(args.chunk_size)
    if args.probe_rows:
        _w_ref = int(args.workers) if int(args.workers) > 0 else _auto_workers("light", free_gb)
        probe_chunk_size = max(1, min(int(args.chunk_size),
                                      math.ceil(int(args.probe_rows) / max(1, _w_ref))))
    if batch_on and jobs_mode:
        exec_units = group_jobs_chunks(exec_jobs, probe_chunk_size)
    elif batch_on:
        exec_units = group_positional_chunks(exec_jobs, probe_chunk_size)
    else:
        exec_units = [[j] for j in exec_jobs]
    unit_ids = {id(u): i for i, u in enumerate(exec_units)}
    units_by_class = {"light": [], "heavy": []}
    for unit in exec_units:
        units_by_class[_job_class(unit[0])].append(unit)

    out_f = open(out_path, "a", newline="")
    total = len(jobs)
    t_start = time.time()
    pool_t0 = t_start
    last_progress = t_start
    written = 0
    failure_count = 0
    completed = skipped
    emitted_pks = set(done_keys)
    try:
        writer = csv.DictWriter(out_f, fieldnames=OUT_FIELDS)
        if out_path.stat().st_size == 0:
            writer.writeheader()
            out_f.flush(); os.fsync(out_f.fileno())
        print(f"[p5a] freeRAM={free_gb:.2f}GB workers_cli={args.workers or 'auto'} "
              f"stall_seconds={float(args.stall_seconds):.0f} "
              f"pending_units={len(exec_units)} pending_jobs={len(exec_jobs)} "
              f"probe_rows={args.probe_rows or '-'} probe_chunk={probe_chunk_size}", flush=True)

        def _watchdog_abort():
            # Hard-exit without pool shutdown (a wedged JVM/worker pool can
            # hang shutdown for tens of minutes).  Orphan workers may finish
            # their current chunk then die when the result channel closes; unfinished
            # episodes got no rows, so the next resume re-queues them.
            print(f"[p5a] ABORT watchdog: 0 new rows in "
                  f"{float(args.stall_seconds):.0f}s", flush=True)
            try:
                out_f.flush(); os.fsync(out_f.fileno())
            except Exception:
                pass
            print(f"[p5a] watchdog abort failures={failure_count} "
                  f"rows_this_run={written}", flush=True)
            os._exit(3)

        def _check_watchdog():
            if time.time() - last_progress > float(args.stall_seconds):
                _watchdog_abort()

        def _emit(job, parsed, wall_s):
            nonlocal written, completed, last_progress
            row = {"split": job["split"], "condition": job["condition"],
                   "episode_id": job["episode_id"], "controller": job["label"],
                   "seed": job["seed_label"], "variant": job.get("variant") or "",
                   "wall_s": wall_s}
            row.update(parsed)
            writer.writerow({k: row.get(k, float("nan")) for k in OUT_FIELDS})
            out_f.flush(); os.fsync(out_f.fileno())
            written += 1
            completed += 1
            last_progress = time.time()
            elapsed = time.time() - t_start
            eff_rate = elapsed / max(1, written)
            eta = eff_rate * max(0, total - completed)
            print(f"[p5a] [{completed}/{total}] {job['episode_id']} "
                  f"{job['label']} seed={job['seed_label']} "
                  f"variant={job.get('variant') or 'base'} "
                  f"cond={job['condition']} slaV3={row.get('slaV3')} "
                  f"wall={float(wall_s):.1f}s eff_rate={eff_rate:.2f}s/row "
                  f"elapsed={elapsed:.0f}s ETA={eta:.0f}s", flush=True)
            return row

        def _log_failure(job, reason):
            # Failures are logged to stderr only -- NO row is ever written
            # for an unfinished episode (resume dedup must stay clean).
            nonlocal failure_count
            failure_count += 1
            print(f"[p5a] FAIL {job['episode_id']} {job['label']} "
                  f"cond={job['condition']} variant={job.get('variant') or 'base'}: "
                  f"{reason}", file=sys.stderr, flush=True)

        _check_watchdog()
        pool_t0 = time.time()
        for job_class in ("light", "heavy"):
            class_units = units_by_class[job_class]
            if not class_units:
                continue
            jvm_opts = _jobs_jvm_opts(job_class, args.xmx_light,
                                       args.xmx_heavy, env_jvm) if batch_on \
                else _resolved_jvm_opts(job_class, args.xmx_light,
                                        args.xmx_heavy, env_jvm)
            workers = int(args.workers) if int(args.workers) > 0 \
                else _auto_workers(job_class, free_gb,
                                   _heap_gb_from_opts(jvm_opts))
            n_jobs_cls = sum(len(u) for u in class_units)
            print(f"[p5a] pool start class={job_class} W={workers} "
                  f"freeRAM={free_gb:.2f}GB jvm={jvm_opts} "
                  f"units={len(class_units)} jobs={n_jobs_cls}", flush=True)
            payloads = []
            for unit in class_units:
                payloads.append({
                    "mode": ("jobs" if jobs_mode else "positional")
                    if batch_on else "single",
                    "jobs": unit,
                    "out_dir": (str(jobs_out_dir(unit[0])) if jobs_mode
                                else str(batch_out_dir(unit[0])))
                    if batch_on else None,
                    "jobs_file": str(jobs_out_dir(unit[0])
                                     / f"jobs_{unit_ids[id(unit)]:05d}.tsv")
                    if jobs_mode else None,
                    "chunk_size": int(probe_chunk_size) if batch_on else 1,
                    "log_file": str(JAVA_OUT_ROOT / "logs"
                                    / (f"jobs_{unit_ids[id(unit)]:05d}.log"
                                       if jobs_mode else
                                       f"positional_{unit_ids[id(unit)]:05d}.log"
                                       if batch_on else
                                       f"single_{unit_ids[id(unit)]:05d}.log")),
                    "jvm_opts": jvm_opts,
                    "timeout_base": float(args.timeout_per_ep_base),
                    "keep_ticks": bool(args.keep_ticks),
                })
            executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers)

            futures = {}
            try:
                for payload in payloads:
                    futures[executor.submit(_execute_unit_worker, payload)] = payload
                while futures:
                    done, _notdone = concurrent.futures.wait(
                        set(futures), timeout=1.0,
                        return_when=concurrent.futures.FIRST_COMPLETED)
                    if not done:
                        if time.time() - last_progress > float(args.stall_seconds):
                            _watchdog_abort()
                        continue
                    for fut in done:
                        payload = futures.pop(fut)
                        try:
                            result = fut.result()
                        except Exception as exc:
                            for job in payload["jobs"]:
                                pk = job_pk(job)
                                if pk not in emitted_pks:
                                    emitted_pks.add(pk)
                                    _log_failure(job, f"worker crashed: {exc}")
                            continue
                        for _failure in result.get("failures", []):
                            _fjob = _failure["job"]
                            _fpk = job_pk(_fjob)
                            if _fpk in emitted_pks:
                                continue
                            emitted_pks.add(_fpk)
                            _log_failure(_fjob, _failure.get("reason", "failed"))
                        for item in result.get("rows", []):
                            job = item["job"]
                            pk = job_pk(job)
                            if pk in emitted_pks:
                                continue
                            emitted_pks.add(pk)
                            if item.get("fail"):
                                _log_failure(job, item["fail"])
                            else:
                                _emit(job, item.get("parsed", {}),
                                      float(item.get("wall_s", 0.0)))
            finally:
                if futures:
                    executor.shutdown(wait=False, cancel_futures=True)
                else:
                    executor.shutdown(wait=True)
            print(f"[p5a] pool done class={job_class} "
                  f"elapsed={time.time() - t_start:.0f}s", flush=True)

        if args.probe_rows is not None:
            probe_wall = time.time() - pool_t0
            eff = probe_wall / max(1, written)
            remaining = max(0, total - completed)
            print(f"[p5a] probe new_rows={written} wall={probe_wall:.1f}s "
                  f"eff_rate={eff:.3f}s/row current_remaining={remaining} "
                  f"projected_current_s={eff * remaining:.1f}", flush=True)
            try:
                step1_ref = len(build_jobs(
                    DEFAULT_SPLITS, ["A", "B"], None, False, seeds_mlp,
                    args.limit_eps_per_split, trim_weak_heavy=trim_enabled,
                    trim_dominated=dominated_enabled))
                pareto_ref = len(build_jobs(
                    DEFAULT_SPLITS, ["A", "B"], None, True, seeds_mlp,
                    args.limit_eps_per_split, trim_weak_heavy=trim_enabled,
                    trim_dominated=dominated_enabled))
                sweep_refs = {
                    s: len(build_sweep_jobs(s, seeds_mlp, None,
                                            args.limit_eps_per_split))
                    for s in ("2a", "2b", "2c")}
                print(f"[p5a] probe raw_remaining_plans step1={step1_ref} "
                      f"pareto_total={pareto_ref} sweep2a={sweep_refs['2a']} "
                      f"sweep2b={sweep_refs['2b']} sweep2c={sweep_refs['2c']}",
                      flush=True)
            except Exception as exc:
                print(f"[p5a] probe raw_remaining_plans unavailable: {exc}",
                      flush=True)
    finally:
        out_f.close()
    print(f"[p5a] done rows_this_run={written} failures={failure_count} "
          f"out={out_path}", flush=True)


if __name__ == "__main__":
    main()