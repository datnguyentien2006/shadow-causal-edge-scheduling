"""Phase 5B testbed edge node (real TCP over loopback, inside WSL2).

One subprocess per edge. Tick loop 100ms on a monotonic schedule:
- generates schedule arrivals[tick][edge] packets: appended to Qn when
  the edge is logically UP at that tick, else to Qb; dropped at
  generation when len(Qn)+len(Qb) >= buffer_cap (dropped_offline while
  down, dropped_online while up).
- sends a telemetry JSON line each tick {tick,qn,qb,head_age_n_s,
  head_age_b_s,up,edge} on the telemetry/control TCP connection
  (loopback TCP stays physically up during logical outages; the outage
  is logical - grants received while down are discarded and counted as
  wasted_tokens, mirrroring twin imperfect semantics approximately).
- receives grant lines {tick,grant_new,grant_back} nonblocking each
  tick; when up, pops grant_back packets from Qb then grant_new from
  Qn (oldest first) and transmits them on the data TCP connection as
  compact lines: P <edge> <is_new> <gen_us> <during_outage> <seq>.
  gen_us is time.monotonic() in microseconds at generation; the sink
  (same host, same monotonic clock) computes delay = receipt - gen.
- after the schedule ticks, a 3s drain phase keeps telemetry/grants/
  transmission flowing with no new arrivals, then prints one summary
  JSON line to stdout.

Mode: real_tcp_impairment_proxy (telemetry delay/loss are applied by
the center's shadow delivery queue; loopback TCP itself is not
impaired - see center_sink.py header).
"""
import argparse
import json
import socket
import sys
import time
from collections import deque
from pathlib import Path

DRAIN_S = 3.0


def _connect(port, timeout_s=30.0):
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            return sock
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def _outage_up(schedule, edge, t):
    for o in schedule.get("outages", []):
        if int(o["edge"]) == edge and float(o["t_start"]) <= t < float(o["t_end"]):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--center-port", type=int, required=True, help="data port")
    ap.add_argument("--telemetry-port", type=int, required=True)
    ap.add_argument("--duration-s", type=float, default=None,
                    help="cap tick loop at this many seconds (default: schedule ticks*dt)")
    args = ap.parse_args()

    schedule = json.loads(Path(args.schedule).read_text())
    dt = float(schedule.get("dt", 0.1))
    cap = int(schedule.get("buffer_cap", 2000))
    edge = int(args.id)
    total_ticks = int(schedule.get("ticks", 300))
    if args.duration_s is not None:
        total_ticks = min(total_ticks, int(float(args.duration_s) / dt))
    duration_s = total_ticks * dt

    tele = _connect(args.telemetry_port)
    data = _connect(args.center_port)
    tele.setblocking(False)

    qn = deque()  # (gen_us, seq, during_outage)
    qb = deque()
    gen_new = gen_back = 0
    dropped_online = dropped_offline = 0
    wasted_tokens = 0
    sent_new = sent_back = 0
    seq = 0
    recv_buf = b""

    def _transmit(grant_new, grant_back, up):
        nonlocal sent_new, sent_back
        if not up:
            return
        lines = []
        for _ in range(min(int(grant_back), len(qb))):
            gen_us, s, during = qb.popleft()
            lines.append(f"P {edge} 0 {gen_us} {during} {s}\n")
            sent_back += 1
        for _ in range(min(int(grant_new), len(qn))):
            gen_us, s, during = qn.popleft()
            lines.append(f"P {edge} 1 {gen_us} {during} {s}\n")
            sent_new += 1
        if lines:
            data.sendall("".join(lines).encode())

    def _poll_grants(up):
        nonlocal recv_buf, wasted_tokens
        try:
            chunk = tele.recv(65536)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            return
        if not chunk:
            return
        recv_buf += chunk
        while b"\n" in recv_buf:
            line, recv_buf = recv_buf.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                g = json.loads(line)
            except ValueError:
                continue
            gn = int(g.get("grant_new", 0)); gb = int(g.get("grant_back", 0))
            if up:
                _transmit(gn, gb, up)
            else:
                wasted_tokens += gn + gb

    t_start = time.monotonic()
    run_end = t_start + duration_s + DRAIN_S
    tick = 0
    while time.monotonic() < run_end:
        now = time.monotonic()
        if tick < total_ticks:
            # per-tick work at logical tick time
            t_logical = tick * dt
            up = _outage_up(schedule, edge, t_logical)
            arrivals = schedule["arrivals"][tick][edge]
            for _ in range(int(arrivals)):
                packet = (int(time.monotonic() * 1e6), seq, 0 if up else 1)
                seq += 1
                if len(qn) + len(qb) >= cap:
                    if up:
                        dropped_online += 1
                    else:
                        dropped_offline += 1
                    continue
                if up:
                    qn.append(packet); gen_new += 1
                else:
                    qb.append(packet); gen_back += 1
            _poll_grants(up)
            now_us = int(time.monotonic() * 1e6)
            frame = {
                "edge": edge,
                "tick": tick,
                "qn": len(qn),
                "qb": len(qb),
                "head_age_n_s": ((now_us - qn[0][0]) / 1e6) if qn else 0.0,
                "head_age_b_s": ((now_us - qb[0][0]) / 1e6) if qb else 0.0,
                "up": bool(up),
            }
            tele.sendall((json.dumps(frame) + "\n").encode())
            tick += 1
            # sleep until next tick boundary
            target = t_start + tick * dt
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        else:
            # drain phase: keep flushing queued packets under grants
            _poll_grants(True)
            time.sleep(0.02)

    summary = {
        "edge": edge,
        "gen_new": gen_new,
        "gen_back": gen_back,
        "dropped_online": dropped_online,
        "dropped_offline": dropped_offline,
        "queued_new_end": len(qn),
        "queued_back_end": len(qb),
        "wasted_tokens": wasted_tokens,
        "sent_new": sent_new,
        "sent_back": sent_back,
    }
    print("EDGE_SUMMARY_JSON " + json.dumps(summary), flush=True)
    for sock in (tele, data):
        try:
            sock.close()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
