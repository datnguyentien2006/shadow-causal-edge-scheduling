"""Phase 5B WSL2 testbed orchestrator (runs on the WINDOWS host).

Spawns center + 8 edge processes inside WSL2 via
  wsl -d <distro> -- bash -lc 'cd /mnt/c/MMT_261/testbed/wsl2 && python3 ...'
Campaign: 45 sequential runs (3 scenarios x 3 reps x 5 controllers),
per-run center/edge logs under testbed/wsl2/runs/, one merged row per
run appended (flush+fsync) to results/p5b/testbed_results.csv with
PK (scenario, rep, ctrl) resume dedup, progress [done/45], a per-run
watchdog, 1s cooldown, and pkill cleanup + orphan (pgrep) check.

Modes:
  (default)        full 45-run campaign (primary-owned execution)
  --smoke          1x S2 rep0 fixed_c2 truncated to --duration-s 10
                   (writes testbed_smoke_results.csv, not the campaign CSV)
  --smoke30        1x S2 rep0 fixed_c2 full 30s (campaign CSV; resume-valid)
  --scenario/--rep/--ctrl/--duration-s   single-run override

Mode is real_tcp_impairment_proxy (see center_sink.py header for the
Step-0B preflight evidence: sudo -n requires a password in WSL2, so
kernel tc-netem on lo is unavailable and deferred).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TB = ROOT / "testbed" / "wsl2"
SCHED_DIR = TB / "schedules"
RUNS_DIR = TB / "runs"
RESULTS_DIR = ROOT / "results" / "p5b"
MODE = "real_tcp_impairment_proxy"
SCENARIOS = ["S1_Ideal", "S2_Imperfect_Reconnect", "S3_Compound_Chaos"]
CONTROLLERS = ["fixed_c2", "dpp_c2", "param_edge_ppo", "dpp_buf", "fifo"]
FIELDS = ["scenario", "rep", "ctrl", "mode", "duration_s",
          "slaV3", "freshPillar", "backPillar", "plrOfflinePillar",
          "plrOnlinePillar", "undeliveredPillar", "slaV3Controllable",
          "freshSloMissRate", "newDelayMean", "newDelayP95",
          "backDelayMean", "backDelayP95", "drainMean",
          "plr", "plrOffline", "plrOnline", "goodput", "backDelivered",
          "generated", "delivered", "queued", "inflight", "dropped",
          "conservation_err", "wall_s",
          "lat_parse_med_us", "lat_parse_p95_us", "lat_obs_p95_us",
          "lat_policy_med_us", "lat_policy_p95_us", "lat_policy_p99_us",
          "lat_alloc_med_us", "lat_alloc_p95_us", "lat_alloc_p99_us",
          "tokens_issued", "grants_issued", "control_ticks"]


def _wsl_path(win_path):
    p = Path(win_path).resolve()
    drive = p.drive[0].lower()
    rest = str(p)[len(p.drive):].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def _run_wsl(distro, cmd, timeout_s=30):
    return subprocess.run(["wsl", "-d", distro, "--", "bash", "-lc", cmd],
                          capture_output=True, text=True, timeout=timeout_s)


def _pkill(distro):
    try:
        _run_wsl(distro, "pkill -f center_sink.py; pkill -f edge_node.py; true",
                 timeout_s=15)
    except Exception:
        pass


def _orphan_count(distro):
    try:
        r = _run_wsl(distro,
                     "pgrep -f '[c]enter_sink.py' | wc -l; pgrep -f '[e]dge_node.py' | wc -l",
                     timeout_s=15)
        nums = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
        return sum(nums)
    except Exception:
        return -1


def _find_summary(log_path, marker):
    if not Path(log_path).exists():
        return None
    found = None
    for line in Path(log_path).read_text(errors="ignore").splitlines():
        if line.startswith(marker):
            try:
                found = json.loads(line[len(marker):].strip())
            except ValueError:
                pass
    return found


def _p95(vals_sorted):
    if not vals_sorted:
        return 0.0
    import math
    idx = int(math.floor(0.95 * (len(vals_sorted) - 1) + 0.5))
    return float(vals_sorted[idx])


def _make_row(scen, rep, ctrl, duration_s, center, edges, wall_s):
    gen_new = sum(int(e.get("gen_new", 0)) for e in edges)
    gen_back = sum(int(e.get("gen_back", 0)) for e in edges)
    drop_off = sum(int(e.get("dropped_offline", 0)) for e in edges)
    drop_on = sum(int(e.get("dropped_online", 0)) for e in edges)
    queued = sum(int(e.get("queued_new_end", 0)) + int(e.get("queued_back_end", 0))
                 for e in edges)
    dropped = drop_off + drop_on
    generated = gen_new + gen_back + dropped
    delivered = int(center.get("delivered_total", 0))
    del_back = int(center.get("delivered_back", 0))
    inflight = 0  # sink counts delivered on TCP receipt; drain-to-EOF (documented)
    conservation_err = generated - (delivered + queued + inflight + dropped)
    plr = (dropped / generated) if generated else 0.0
    plr_off = (drop_off / generated) if generated else 0.0
    plr_on = (drop_on / generated) if generated else 0.0
    bd = (del_back / gen_back) if gen_back > 0 else 1.0
    fresh = (float(center.get("newDelayMean", 0.0)) / 0.5
             + float(center.get("newDelayP95", 0.0)) / 2.0
             + 25.0 * float(center.get("freshSloMissRate", 0.0)))
    back = (float(center.get("backDelayMean", 0.0)) / 30.0
            + float(center.get("backDelayP95", 0.0)) / 60.0
            + float(center.get("drainMean", 0.0)) / 30.0)
    pil_off = 150.0 * plr_off
    pil_on = 150.0 * plr_on
    undel = 50.0 * (1.0 - bd)
    sla = fresh + back + pil_off + pil_on + undel
    lat = center.get("latency_us", {}) or {}
    def _lat(phase, key):
        return float((lat.get(phase, {}) or {}).get(key, 0.0))
    row = {
        "scenario": scen, "rep": int(rep), "ctrl": ctrl, "mode": MODE,
        "duration_s": float(duration_s),
        "slaV3": sla, "freshPillar": fresh, "backPillar": back,
        "plrOfflinePillar": pil_off, "plrOnlinePillar": pil_on,
        "undeliveredPillar": undel,
        "slaV3Controllable": sla - pil_off,
        "freshSloMissRate": float(center.get("freshSloMissRate", 0.0)),
        "newDelayMean": float(center.get("newDelayMean", 0.0)),
        "newDelayP95": float(center.get("newDelayP95", 0.0)),
        "backDelayMean": float(center.get("backDelayMean", 0.0)),
        "backDelayP95": float(center.get("backDelayP95", 0.0)),
        "drainMean": float(center.get("drainMean", 0.0)),
        "plr": plr, "plrOffline": plr_off, "plrOnline": plr_on,
        "goodput": (delivered / generated) if generated else 0.0,
        "backDelivered": bd,
        "generated": generated, "delivered": delivered, "queued": queued,
        "inflight": inflight, "dropped": dropped,
        "conservation_err": conservation_err,
        "wall_s": float(wall_s),
        "lat_parse_med_us": _lat("parse", "med_us"),
        "lat_parse_p95_us": _lat("parse", "p95_us"),
        "lat_obs_p95_us": _lat("obs", "p95_us"),
        "lat_policy_med_us": _lat("policy", "med_us"),
        "lat_policy_p95_us": _lat("policy", "p95_us"),
        "lat_policy_p99_us": _lat("policy", "p99_us"),
        "lat_alloc_med_us": _lat("alloc_dispatch", "med_us"),
        "lat_alloc_p95_us": _lat("alloc_dispatch", "p95_us"),
        "lat_alloc_p99_us": _lat("alloc_dispatch", "p99_us"),
        "tokens_issued": int(center.get("tokens_issued", 0)),
        "grants_issued": int(center.get("grants_issued", 0)),
        "control_ticks": int(center.get("control_ticks", 0)),
    }
    return row


def _run_one(distro, scen, rep, ctrl, duration_s, port_base):
    sched_win = SCHED_DIR / f"{scen}_r{rep}.json"
    tag = f"{scen}_r{rep}_{ctrl}_d{int(duration_s)}s"
    run_dir = RUNS_DIR / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_port = port_base
    tele_port = port_base + 1
    watchdog_s = int(duration_s) + 35
    ready_win = run_dir / "ready.txt"
    if ready_win.exists():
        ready_win.unlink()
    center_log = run_dir / "center.log"
    center_cmd = (
        f"cd {_wsl_path(TB)} && timeout {watchdog_s} python3 center_sink.py "
        f"--schedule {_wsl_path(sched_win)} --ctrl {ctrl} "
        f"--port {data_port} --telemetry-port {tele_port} "
        f"--duration-s {duration_s} --ready-file {_wsl_path(ready_win)} "
        f"> {_wsl_path(center_log)} 2>&1; echo CENTER_RC=$? >> {_wsl_path(center_log)}"
    )
    t0 = time.monotonic()
    center_proc = subprocess.Popen(["wsl", "-d", distro, "--", "bash", "-lc", center_cmd])
    deadline = t0 + 25.0
    while not ready_win.exists():
        if center_proc.poll() is not None:
            raise RuntimeError(f"center exited early rc={center_proc.returncode}; see {center_log}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"center ready timeout; see {center_log}")
        time.sleep(0.2)
    edge_procs = []
    edge_logs = []
    def _launch_edge(eid):
        elog = run_dir / f"edge{eid}.log"
        cmd = (
            f"cd {_wsl_path(TB)} && python3 edge_node.py --id {eid} "
            f"--schedule {_wsl_path(sched_win)} --center-port {data_port} "
            f"--telemetry-port {tele_port} --duration-s {duration_s} "
            f"> {_wsl_path(elog)} 2>&1"
        )
        return subprocess.Popen(["wsl", "-d", distro, "--", "bash", "-lc", cmd]), elog
    for eid in range(8):
        _p, _elog = _launch_edge(eid)
        edge_procs.append(_p); edge_logs.append(_elog)
    time.sleep(1.0)
    for eid in range(8):
        if edge_procs[eid].poll() is not None:
            print(f"[p5b] edge{eid} launch retry (rc={edge_procs[eid].poll()})", flush=True)
            try:
                edge_procs[eid].kill()
            except Exception:
                pass
            edge_procs[eid], edge_logs[eid] = _launch_edge(eid)
    try:
        center_proc.wait(timeout=watchdog_s + 15)
    except subprocess.TimeoutExpired:
        print(f"[p5b] WATCHDOG timeout {tag} after {watchdog_s + 15}s; killing", flush=True)
        _pkill(distro)
        try:
            center_proc.wait(timeout=10)
        except Exception:
            center_proc.kill()
    for p in edge_procs:
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
    wall_s = time.monotonic() - t0
    center = _find_summary(center_log, "CENTER_SUMMARY_JSON ")
    edges = []
    for elog in edge_logs:
        s = _find_summary(elog, "EDGE_SUMMARY_JSON ")
        if s is None:
            raise RuntimeError(f"missing edge summary in {elog}")
        edges.append(s)
    if center is None:
        raise RuntimeError(f"missing center summary in {center_log}")
    row = _make_row(scen, rep, ctrl, duration_s, center, edges, wall_s)
    return row, run_dir


def _ensure_schedules(force=False):
    SCHED_DIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(TB))
    import schedules as sched_mod
    for scen in SCENARIOS:
        for rep in (0, 1, 2):
            path = SCHED_DIR / f"{scen}_r{rep}.json"
            if force or not path.exists():
                doc = sched_mod.generate(scen, rep)
                path.write_text(json.dumps(doc, indent=1) + "\n")
                print(f"[p5b] generated {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distro", default="Ubuntu-24.04")
    ap.add_argument("--smoke", action="store_true",
                    help="S2 rep0 fixed_c2 with --duration-s 10 (smoke CSV)")
    ap.add_argument("--smoke30", action="store_true",
                    help="S2 rep0 fixed_c2 full-duration (campaign CSV row)")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--ctrl", default=None)
    ap.add_argument("--duration-s", type=float, default=None)
    ap.add_argument("--duration_s", dest="duration_s2", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--force-new", action="store_true")
    ap.add_argument("--regen", action="store_true", help="regenerate all schedules")
    args = ap.parse_args()
    duration_s = args.duration_s2 if args.duration_s2 is not None else args.duration_s

    if args.smoke:
        jobs = [("S2_Imperfect_Reconnect", 0, "fixed_c2", 10.0)]
        out_path = Path(args.out) if args.out else (RESULTS_DIR / "testbed_smoke_results.csv")
    elif args.smoke30:
        jobs = [("S2_Imperfect_Reconnect", 0, "fixed_c2", 30.0)]
        out_path = Path(args.out) if args.out else (RESULTS_DIR / "testbed_results.csv")
    elif args.scenario or args.ctrl or args.rep is not None or duration_s is not None:
        jobs = [(args.scenario or "S2_Imperfect_Reconnect",
                 int(args.rep) if args.rep is not None else 0,
                 args.ctrl or "fixed_c2",
                 float(duration_s) if duration_s is not None else 30.0)]
        out_path = Path(args.out) if args.out else (RESULTS_DIR / "testbed_results.csv")
    else:
        jobs = [(scen, rep, ctrl, 30.0)
                for scen in SCENARIOS for rep in (0, 1, 2) for ctrl in CONTROLLERS]
        out_path = Path(args.out) if args.out else (RESULTS_DIR / "testbed_results.csv")

    _ensure_schedules(force=args.regen)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if args.force_new and out_path.exists():
        out_path.unlink()
        print(f"[p5b] --force-new: truncated {out_path}", flush=True)
    done_keys = set()
    if args.resume and out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, newline="") as f:
            for r in csv.DictReader(f):
                done_keys.add((r.get("scenario"), r.get("rep"), r.get("ctrl")))
        print(f"[p5b] resume: {len(done_keys)} rows already done in {out_path}", flush=True)
    total = len(jobs)
    completed = sum(1 for (s, rp, c, _d) in jobs
                    if (s, str(rp), c) in done_keys)
    failures = 0
    port_base = 24100
    out_f = open(out_path, "a", newline="")
    try:
        writer = csv.DictWriter(out_f, fieldnames=FIELDS)
        if out_path.stat().st_size == 0:
            writer.writeheader()
            out_f.flush(); os.fsync(out_f.fileno())
        for (scen, rep, ctrl, dur) in jobs:
            if (scen, str(rep), ctrl) in done_keys:
                print(f"[p5b] skip done {scen} r{rep} {ctrl}", flush=True)
                continue
            print(f"[p5b] [{completed + 1}/{total}] {scen} r{rep} {ctrl} duration={dur}s "
                  f"ports={port_base}/{port_base + 1}", flush=True)
            try:
                row, run_dir = _run_one(args.distro, scen, rep, ctrl, dur, port_base)
            except Exception as exc:
                print(f"[p5b] FAIL {scen} r{rep} {ctrl}: {exc}", file=sys.stderr, flush=True)
                failures += 1
                _pkill(args.distro)
                continue
            finally:
                port_base += 2
                if port_base > 64000:
                    port_base = 24100
            writer.writerow(row)
            out_f.flush(); os.fsync(out_f.fileno())
            completed += 1
            orphans = _orphan_count(args.distro)
            print(f"[p5b] [{completed}/{total}] {scen} r{rep} {ctrl} "
                  f"slaV3={row['slaV3']:.3f} generated={row['generated']} "
                  f"delivered={row['delivered']} queued={row['queued']} "
                  f"dropped={row['dropped']} conservation_err={row['conservation_err']} "
                  f"wall={row['wall_s']:.1f}s orphans={orphans} run_dir={run_dir}", flush=True)
            time.sleep(1.0)
    finally:
        out_f.close()
    if failures:
        print(f"[p5b] FAILED runs={failures} (resume to retry)", flush=True)
        sys.exit(1)
    print(f"[p5b] done out={out_path}", flush=True)


if __name__ == "__main__":
    main()
