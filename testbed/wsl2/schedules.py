"""Phase 5B schedule generator (WSL2 testbed contract format).

Generates testbed/wsl2/schedules/<SCEN>_r<rep>.json for
SCEN in S1_Ideal, S2_Imperfect_Reconnect, S3_Compound_Chaos, rep 0..2.
Deterministic: RNG seeded by sha256(scenario, rep) -> regenerating a
scenario/rep yields a byte-identical file.

Contract (exact keys):
{"scenario","rep","ticks":300,"dt":0.1,"n_edges":8,"buffer_cap":2000,
 "arrivals": [[int per edge] x300 ticks],
 "outages":[{"edge":i,"t_start":s,"t_end":s},...],
 "sink_windows":[{"t_start":s,"t_end":s,"factor":0.4|0.3}...],
 "condB": bool, "telemetry_delay_s":0.0|0.3, "telemetry_loss":0.0|0.02,
 "base_sink_per_tick":120}
Arrivals are precomputed Poisson(lambda_edge * tick_multiplier) counts,
lambda_edge = 6.0/tick for every edge (~14400 packets/run at 1x).
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

SCENARIOS = ("S1_Ideal", "S2_Imperfect_Reconnect", "S3_Compound_Chaos")
N_TICKS = 300
DT = 0.1
N_EDGES = 8
BUFFER_CAP = 2000
LAMBDA = 6.0
BASE_SINK_PER_TICK = 120


def _seed_for(scenario, rep):
    digest = hashlib.sha256(f"{scenario}:{rep}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _poisson(rng, lam):
    """Knuth Poisson sampler (lam <= ~11 here, cheap and exact)."""
    if lam <= 0:
        return 0
    threshold = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        p *= rng.random()
        if p <= threshold:
            return k
        k += 1


def _scenario_spec(scenario):
    """(outages, sink_windows, condB, telemetry_delay_s, telemetry_loss,
    surge_window_or_None) with surge=(t_start, t_end, multiplier)."""
    if scenario == "S1_Ideal":
        return [], [], False, 0.0, 0.0, None
    if scenario == "S2_Imperfect_Reconnect":
        outages = [{"edge": 2, "t_start": 5.0, "t_end": 13.0},
                   {"edge": 5, "t_start": 5.0, "t_end": 13.0}]
        windows = [{"t_start": 14.0, "t_end": 21.0, "factor": 0.4}]
        return outages, windows, True, 0.3, 0.02, None
    if scenario == "S3_Compound_Chaos":
        outages = [{"edge": 0, "t_start": 4.0, "t_end": 12.0},
                   {"edge": 3, "t_start": 4.0, "t_end": 12.0},
                   {"edge": 1, "t_start": 9.0, "t_end": 17.0},
                   {"edge": 6, "t_start": 9.0, "t_end": 17.0}]
        windows = [{"t_start": 11.0, "t_end": 22.0, "factor": 0.3}]
        return outages, windows, True, 0.3, 0.02, (10.0, 20.0, 1.8)
    raise KeyError(scenario)


def generate(scenario, rep):
    outages, windows, cond_b, delay_s, loss, surge = _scenario_spec(scenario)
    rng = random.Random(_seed_for(scenario, rep))
    arrivals = []
    for tick in range(N_TICKS):
        t = tick * DT
        mult = 1.0
        if surge is not None and surge[0] <= t < surge[1]:
            mult = surge[2]
        arrivals.append([_poisson(rng, LAMBDA * mult) for _ in range(N_EDGES)])
    return {
        "scenario": scenario,
        "rep": int(rep),
        "ticks": N_TICKS,
        "dt": DT,
        "n_edges": N_EDGES,
        "buffer_cap": BUFFER_CAP,
        "arrivals": arrivals,
        "outages": outages,
        "sink_windows": windows,
        "condB": bool(cond_b),
        "telemetry_delay_s": float(delay_s),
        "telemetry_loss": float(loss),
        "base_sink_per_tick": BASE_SINK_PER_TICK,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "schedules"))
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--rep", type=int, default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [args.scenario] if args.scenario else list(SCENARIOS)
    reps = [args.rep] if args.rep is not None else [0, 1, 2]
    for scen in scenarios:
        for rep in reps:
            doc = generate(scen, rep)
            path = out_dir / f"{scen}_r{rep}.json"
            path.write_text(json.dumps(doc, indent=1) + "\n")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            total = sum(sum(row) for row in doc["arrivals"])
            print(f"wrote {path} sha256={sha} total_arrivals={total}")


if __name__ == "__main__":
    main()
