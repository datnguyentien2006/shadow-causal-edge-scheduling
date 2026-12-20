"""Tick-by-tick parity debugger: V1 TwinSim vs the unified njit kernel.

Compares, per K=5 macro step, the kernel's cumulative counters against V1's
registry: tick counter, generated/delivered per class, queued totals. Prints
the FIRST diverging macro and field. Read-only w.r.t. V1.

Usage: python v2/tests/debug_tick_parity.py [--ep v35_val_N6_derated/ep000] [--cond A|B0|B2]
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "ml" / "env"))

from backfill_twin import (K_ARRIVE, K_EMIT, K_GRANT, K_LINK, K_NORTH, K_SENDUP,  # noqa: E402
                           INGEST_DELAY, SENSOR_LATENCY, ParamEdgePolicy, TwinSim)
from vec_edge_env import VecEdgeEnv  # noqa: E402


def drain_to_boundary(sim):
    """Process V1 events up to (excluding) the next scheduler tick.

    The unified kernel ends a macro step when the next heap event is a tick,
    so this aligns V1's state to the same boundary before comparison.
    """
    heap = sim.heap
    end_s = 655.0
    while heap and heap[0][2] != 6 and heap[0][0] <= end_s + 1e-9:  # K_TICK
        t, _seq, kind, payload = __import__("heapq").heappop(heap)
        sim.now = t
        if kind == K_SENDUP:
            sim._on_sendup(payload, t)
        elif kind == K_ARRIVE:
            sim._on_arrive(payload, t)
        elif kind == K_EMIT:
            sim.seq += 1
            __import__("heapq").heappush(heap, (t + SENSOR_LATENCY + INGEST_DELAY, sim.seq, K_SENDUP, payload[0]))
        elif kind == K_LINK:
            sim._on_link(payload[0], payload[1], t)
        elif kind == K_GRANT:
            sim._on_grant(payload[0], payload[1], t)
        elif kind == K_NORTH:
            sim._north_update(payload, t)

CONDS = {
    "A": {},
    "B0": dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=0,
               grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True),
    "B2": dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
               grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", default="v35_val_N6_derated/ep000")
    ap.add_argument("--cond", default="A", choices=sorted(CONDS))
    a = ap.parse_args()
    data_root = Path(os.environ.get("V2_DATA_ROOT", str(ROOT / "data")))
    ep = data_root / "traces" / a.ep
    kw = CONDS[a.cond]
    sim = TwinSim(str(ep), **kw)
    env = VecEdgeEnv(n_envs=1, n_max=int(sim.n), ticks=6550)
    env.reset_from_v1_paths([(ep, kw)])
    pol = ParamEdgePolicy(0.2, 0.0, 0.75)
    first = None
    macro = 0
    while not sim.finished and macro < 1400:
        for _ in range(5):
            if sim.finished:
                break
            sim.step_until_next_tick(pol)
        if not sim.finished:
            drain_to_boundary(sim)
        env.step_mode(1)
        ki = env._ub.ki[0]
        r = sim.reg
        qn = sum(len(ed["new_q"]) for ed in sim.edges)
        qb = sum(len(ed["back_q"]) for ed in sim.edges)
        checks = {
            "tick": (sim.tick_counter, int(ki[3])),
            "gen_new": (r["gen_new"], int(ki[9])),
            "gen_back": (r["gen_back"], int(ki[10])),
            "deliv_new": (r["deliv_new"], int(ki[11])),
            "deliv_back": (r["deliv_back"], int(ki[12])),
            "qn_tot": (qn, int(ki[5])),
            "qb_tot": (qb, int(ki[6])),
        }
        for name, (v1, v2) in checks.items():
            if v1 != v2:
                first = (macro, name, v1, v2)
                break
        if first:
            break
        macro += 1
    if first:
        m, name, a1, a2 = first
        print(f"FIRST_DIVERGENCE macro={m} tick={m * 5} field={name} v1={a1} vec={a2}")
    else:
        print(f"FIRST_DIVERGENCE NONE (all counters identical for {macro} macros / {macro * 5} ticks)")
    m1 = sim.metrics()
    m2 = env._ub.metrics(0)
    print(f"final: v1 sla={m1['slaV3']:.6f} vec sla={m2['slaV3']:.6f} diff={abs(m1['slaV3'] - m2['slaV3']):.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

