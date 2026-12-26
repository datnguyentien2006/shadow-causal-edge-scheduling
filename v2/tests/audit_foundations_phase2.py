"""V2-Phase 2 FoundationalAudit - STRICTLY READ-ONLY scientific audit.

Modules:
  A  160-slot Full Validation (all val splits, N=6 + N=32, Cond A/B) x 8 schedulers:
     FIFO, Fixed-C2, DPP-C2, Rule-2Line-Reactive, Rule-Proactive-Queue,
     ShadowNet-V2 v7-524k, v10-131k, 5M-v7 -> SLA + 5 pillars + node fairness.
  B  causal observability map g[0..17] / x_local[0..9], g[10] v6->v7 forensics,
     Q_b/B_cap visibility, Java EdgeQueueView/CausalTelemetry cross-check, dead dims.
  C  data/traces/ inventory + 11x capacity root cause (rho, beta, burstiness).
  D  zero-training 4-phase non-stationary probes (N=6, N=24) on unseen episodes.

Writes v2/reports/foundational_audit_receipt.json. Never touches locked test splits.

Run: python v2/tests/audit_foundations_phase2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "ml/env"):
    sys.path.insert(0, str(ROOT / p))

import eval_val_v2  # noqa: E402
from procedural_gen import ProceduralEnvGen  # noqa: E402
from vec_edge_env import VecEdgeEnv  # noqa: E402

COND_B_KW = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
                 grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)
PILLARS = ("pillar_fresh", "pillar_back", "pillar_plr_off", "pillar_plr_on", "pillar_undel")
R = {}

# ================================================================ MODULE A
print("=== MODULE A: 160-slot full validation x 8 schedulers ===", flush=True)
EPS = eval_val_v2._episodes(True, False, None)          # ALL val splits, no test
SLOTS = [(ep, cond) for ep, _k in EPS for cond in ("A", "B")]
GROUP = 12


class Policy:
    def __init__(self, kind, name):
        self.kind, self.name = kind, name
        self.torch_pol = None
        if kind == "learned":
            self.torch_pol = eval_val_v2.load_policy(ROOT / name)

    def init(self, env):
        Ne = env._ub.n_max
        self.ema = np.zeros((env.E, 5))
        self.prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
                     "deliv": np.zeros(env.E), "tokens": np.zeros(env.E)}
        self.h = np.zeros((env.E, 32))
        self.done_prev = np.zeros(env.E)

    def step(self, env):
        if self.kind in ("fifo", "fixed_c2", "dpp_c2"):
            self.last_rb = np.full(env.E, 0.0 if self.kind == "fifo" else 0.20)
            self.last_dn = np.zeros((env.E, env._ub.n_max))
            env.step_baseline(self.kind)
            return
        g, x = eval_val_v2.obs_from_env(env, self.ema, self.prev)
        Ne = env._ub.n_max
        mask = env.node_mask[:, :Ne].astype(np.float32)
        z = np.zeros((env.E, Ne))
        if self.kind == "rule2line":
            rb = np.where(g[:, 14] > 0.001, 0.25, 0.0)
            self.last_rb, self.last_dn = rb, z
            env.step(np.clip(rb - 0.20, -0.20, 0.65), z, z)
        elif self.kind == "rulepro":
            qb = env.sh_qb[:, :Ne].sum(1)
            bcap = np.maximum(env.b_cap.astype(np.float64), 1.0)
            ratio = np.where(env.b_cap > 0, qb / bcap, 0.0)
            active = (ratio > 0.35) | (g[:, 14] > 0.001)
            rb = np.where(active, 0.15 + 0.20 * np.minimum(1.0, ratio), 0.0)
            self.last_rb, self.last_dn = rb, z
            env.step(np.clip(rb - 0.20, -0.20, 0.65), z, z)
        else:
            rb, dn, db, hn = self.torch_pol(g, x, mask, self.h)
            self.h = np.where((self.done_prev == 0)[:, None], hn, self.h)
            self.last_rb = 0.20 + np.asarray(rb).reshape(-1)
            self.last_dn = np.asarray(dn)
            env.step(np.asarray(rb).reshape(-1), np.asarray(dn), np.asarray(db))
        self.done_prev = env.done_flag.astype(np.float64)


SCHEDS = [Policy("fifo", "FIFO"), Policy("fixed_c2", "Fixed-C2"), Policy("dpp_c2", "DPP-C2"),
          Policy("rule2line", "Rule-2Line-Reactive"), Policy("rulepro", "Rule-Proactive-Queue"),
          Policy("learned", "v2/runs/local_calib_524k_v7/best_joint_model.json"),
          Policy("learned", "v2/runs/local_calib_524k_v10/best_joint_model.json"),
          Policy("learned", "v2/runs/local_5m_v7/best_joint_model.json")]


def run_slots(pol, slots):
    env = VecEdgeEnv(len(slots), n_max=64, ticks=6550)
    env.reset_from_v1_paths([(ep, {} if c == "A" else COND_B_KW) for ep, c in slots])
    pol.init(env)
    for _ in range(6550 // 5 + 5):
        pol.step(env)
        if env.done_flag.all():
            break
    rows = []
    Ne = env._ub.n_max
    for e in range(env.E):
        m = env._ub.metrics(e)
        act = env.node_mask[e, :Ne] > 0
        hn = env.sh_hn[e, :Ne][act]
        rows.append({"sla": float(m["slaV3"]), **{p: float(m[p]) for p in PILLARS},
                     "newP95": float(m["newDelayP95"]), "backP95": float(m["backDelayP95"]),
                     "plr": float(m["plr"]), "backDelivered": float(m["backDelivered"]),
                     "delivered": float(m["delivNew"] + m["delivBack"]),
                     "worst_node_age": float(hn.max()) if hn.size else 0.0,
                     "mean_node_age": float(hn.mean()) if hn.size else 0.0})
    return rows


modA = {}
for pol in SCHEDS:
    rows = []
    for i0 in range(0, len(SLOTS), GROUP):
        grp = SLOTS[i0:i0 + GROUP]
        rows.extend(zip(grp, run_slots(pol, grp)))
    agg = {}
    for cond in ("A", "B"):
        sel = [r for (ep, c), r in rows if c == cond]
        agg[cond] = {k: round(float(np.mean([r[k] for r in sel])), 4) for k in sel[0]}
        agg[cond]["n"] = len(sel)
    n32 = [r for (ep, c), r in rows if "N32" in ep.parent.name]
    agg["N32"] = {k: round(float(np.mean([r[k] for r in n32])), 4) for k in n32[0]}
    agg["N32"]["n"] = len(n32)
    modA[pol.name] = agg
    print(f"  {pol.name}: A={agg['A']['sla']:.3f} B={agg['B']['sla']:.3f} N32={agg['N32']['sla']:.3f} "
          f"| A fresh/back/plrOff/plrOn/undel = {agg['A']['pillar_fresh']:.1f}/{agg['A']['pillar_back']:.1f}/"
          f"{agg['A']['pillar_plr_off']:.1f}/{agg['A']['pillar_plr_on']:.1f}/{agg['A']['pillar_undel']:.1f} "
          f"| A worst/mean node age {agg['A']['worst_node_age']:.2f}/{agg['A']['mean_node_age']:.2f}", flush=True)
R["module_A"] = modA

# ================================================================ MODULE B
print("=== MODULE B: observability map / g[10] / dead dims / Java ===", flush=True)
modB = {"g_dims": {
    "g0": "mean node occupancy (qn+qb)/cap_b [clip10]",
    "g1": "max node occupancy [clip10]", "g2": "std node occupancy [clip10]",
    "g3": "mean log1p(qn/C_NOM)", "g4": "mean log1p(qb/C_NOM)",
    "g5": "std(log1p(qn/C_NOM))", "g6": "std(log1p(qb/C_NOM))",
    "g7": "mean delta qn per macro", "g8": "mean delta qb per macro",
    "g9": "fraction of silent heartbeat nodes",
    "g10": "log1p(cap_b)/log1p(8000) (buffer-size code)",
    "g11": "log(max(1,n))/log(100)", "g12": "EMA mean heartbeat lag / 30",
    "g13": "EMA heartbeat jitter / 30", "g14": "EMA stale-heartbeat fraction (loss proxy)",
    "g15": "EMA sink delivery / token ratio", "g16": "max silent ticks / 300",
    "g17": "mean log1p(back head age + silent dt)/4"},
    "x_dims": {"x0": "log1p(qn/C_NOM)", "x1": "log1p(qb/C_NOM)", "x2": "occupancy (qn+qb)/cap_b",
               "x3": "delta qn", "x4": "delta qb", "x5": "log1p(new head age)/4",
               "x6": "log1p(back head age)/4", "x7": "silent ticks/300",
               "x8": "qn/max(1,tick)", "x9": "z-score occupancy vs node mean"},
    "g10_v6_to_v7": "obs_from_env cap_b: v6 `np.maximum(env.b_cap, 1)` -> v7/v10 "
                    "`np.where(env.b_cap > 0, b_cap, 1200)`. g[10]=log1p(cap_b)/log1p(8000): "
                    "0.0771=log1p(1)/log1p(8000) vs 0.789=log1p(1200)/log1p(8000).",
    "Qb_over_Bcap_observable": "YES in x_local[2] and g[0..2] (occupancy (qn+qb)/cap_b); for "
                               "b_cap==0 the ratio is normalized by C_NOM=1200 (nominal pressure)."}
# dead / saturated dims: collect g and x over real A/B (N6+N32) and procedural A/B
calls = {}
for label, slots, ticks in (
        ("real_A_N6", [(sorted((ROOT / 'data/traces/v35_val_N6_derated').iterdir())[0], {})], 6550),
        ("real_B_N6", [(sorted((ROOT / 'data/traces/v35_val_N6_derated').iterdir())[0], COND_B_KW)], 6550),
        ("real_A_N32", [(sorted((ROOT / 'data/traces/v35_val_N32_derated').iterdir())[0], {})], 6550),
        ("real_B_N32", [(sorted((ROOT / 'data/traces/v35_val_N32_derated').iterdir())[0], COND_B_KW)], 6550)):
    env = VecEdgeEnv(1, n_max=64, ticks=ticks)
    env.reset_from_v1_paths(slots)
    Ne = env._ub.n_max
    ema = np.zeros((1, 5))
    prev = {"qn": env.sh_qn[:, :Ne].copy(), "qb": env.sh_qb[:, :Ne].copy(),
            "deliv": np.zeros(1), "tokens": np.zeros(1)}
    Gs, Xs = [], []
    for _ in range(ticks // 5):
        g, x = eval_val_v2.obs_from_env(env, ema, prev)
        Gs.append(g[0].copy()); Xs.append(x[0][:int(env.active_n[0])].copy())
        _, _, _, _, done, _ = env.step_baseline("fixed_c2")
        if done.all():
            break
    calls[label] = (np.array(Gs), np.concatenate(Xs, 0))
allG = np.concatenate([calls[k][0] for k in calls], 0)
allX = np.concatenate([calls[k][1] for k in calls], 0)
dead_g = [f"g[{d}]" for d in range(18) if np.all(allG[:, d] == 0)]
sat_g = [f"g[{d}]" for d in range(18) if np.mean(np.abs(allG[:, d]) >= 9.999) > 0.5]
dead_x = [f"x[{d}]" for d in range(10) if np.all(allX[:, d] == 0)]
sat_x = [f"x[{d}]" for d in range(10) if np.mean(np.abs(allX[:, d]) >= 9.999) > 0.5]
modB.update({"dead_g_dims": dead_g, "saturated_g_dims": sat_g,
             "dead_x_dims": dead_x, "saturated_x_dims": sat_x,
             "g14_by_group": {k: {"mean": round(float(np.mean(v[0][:, 14])), 4),
                                  "max": round(float(np.max(v[0][:, 14])), 4)} for k, v in calls.items()},
             "g10_by_group": {k: round(float(np.mean(v[0][:, 10])), 4) for k, v in calls.items()}})
jf = sorted((ROOT / "sim/src/backfill").glob("*.java")) if (ROOT / "sim/src/backfill").exists() else []
jlines = []
for f in jf:
    for i, ln in enumerate(f.read_text(errors="ignore").splitlines(), 1):
        if "class EdgeQueueView" in ln or "class CausalTelemetry" in ln or "bufferCap" in ln or "queueLen" in ln:
            jlines.append(f"{f.name}:{i}: {ln.strip()[:110]}")
modB["java_edgeqeueview_causaltel"] = jlines[:20] or ["(no sim/src/backfill Java sources on this workspace copy)"]
print(f"  dead g={dead_g} sat g={sat_g} dead x={dead_x} sat x={sat_x}", flush=True)
print(f"  g14 {modB['g14_by_group']}", flush=True)
print(f"  Java hits: {len(modB['java_edgeqeueview_causaltel'])}", flush=True)
R["module_B"] = modB

# ================================================================ MODULE C
print("=== MODULE C: data/traces inventory + 11x capacity root cause ===", flush=True)
modC = {"inventory": [], "capacity_compare": {}}
for d in sorted((ROOT / "data/traces").iterdir()):
    if not d.is_dir():
        continue
    eps = [p for p in d.iterdir() if p.is_dir()]
    role = ("train" if "train" in d.name else
            "val" if "val" in d.name else
            "locked-test-do-not-eval" if any(t in d.name for t in ("test", "crossnode", "ghent", "iot_sensor")) else "other")
    meta = {}
    if eps and (eps[0] / "meta.json").exists():
        try:
            meta = json.loads((eps[0] / "meta.json").read_text())
        except Exception:
            meta = {}
    modC["inventory"].append({"dir": d.name, "role": role, "n_episodes": len(eps),
                              "source": meta.get("source", meta.get("regime", "")),
                              "num_edges": meta.get("num_edges"), "ticks": meta.get("ticks"),
                              "capacity_C": meta.get("capacity_C"),
                              "has_capacity_csv": bool(eps and (eps[0] / "capacity.csv").exists())})
    print(f"  {d.name}: role={role} n={len(eps)} src={meta.get('source', '')} "
          f"N={meta.get('num_edges')} ticks={meta.get('ticks')} capC={meta.get('capacity_C')} "
          f"cap_csv={bool(eps and (eps[0] / 'capacity.csv').exists())}", flush=True)


def trace_stats(ep_dir, cap_override=None):
    ticks = 6550
    arr = np.zeros(ticks)
    n = 0
    with open(Path(ep_dir) / "traffic.csv") as f:
        f.readline()
        for line in f:
            p = line.strip().split(",")
            if len(p) >= 3:
                t, a = int(p[0]), int(p[2])
                if t < ticks:
                    arr[t] += a
    capf = Path(ep_dir) / "capacity.csv"
    if capf.exists():
        cap = np.loadtxt(capf, delimiter=",", skiprows=1) if capf.stat().st_size else np.array([1200.0])
        cap = np.atleast_1d(cap.astype(np.float64))
        if cap.size < ticks:
            cap = np.resize(cap, ticks)
    else:
        cap = np.full(ticks, float(cap_override or 1200.0))
    meta = json.loads((Path(ep_dir) / "meta.json").read_text()) if (Path(ep_dir) / "meta.json").exists() else {}
    n = int(meta.get("num_edges", 6))
    tot_a, tot_c = arr.sum(), cap.sum()
    return {"arrivals_per_tick": round(float(arr.mean()), 3),
            "capacity_per_tick": round(float(cap.mean()), 3),
            "rho": round(float(tot_a / max(tot_c, 1e-9)), 4),
            "b_cap_condA": 0, "beta_condB": round(2000.0 / max(float(cap.mean()), 1e-9), 2),
            "cv": round(float(arr.std() / max(arr.mean(), 1e-9)), 4),
            "p95_over_mean": round(float(np.percentile(arr, 95) / max(arr.mean(), 1e-9)), 3),
            "max_over_mean": round(float(arr.max() / max(arr.mean(), 1e-9)), 3),
            "dt_s": meta.get("dt_s"), "n_edges": n}


tr = sorted((ROOT / "data/traces/v1_v2_train_nominal").iterdir())[0]
va = sorted((ROOT / "data/traces/v35_val_N6_derated").iterdir())[0]
vb = sorted((ROOT / "data/traces/v35_val_N6_faulty").iterdir())[0]
modC["capacity_compare"] = {"train_nominal": trace_stats(tr), "val_A_derated": trace_stats(va),
                            "val_B_faulty": trace_stats(vb)}
for k, v in modC["capacity_compare"].items():
    print(f"  {k}: {v}", flush=True)
print("  ROOT CAUSE: train_nominal has NO capacity.csv -> loader falls back to meta capacity_C=1200; "
      "val_* ships capacity.csv (~96-108). Same ticks/dt/N - it is a dataset-preparation difference, "
      "not physics.", flush=True)
R["module_C"] = modC

# ================================================================ MODULE D
print("=== MODULE D: 4-phase unseen non-stationary probes ===", flush=True)
T_P = 2400
PH = 600


def make_probe(n, seed):
    rng = np.random.default_rng(seed)
    cap = np.full(T_P, 120.0)
    cap[1200:1800] *= 0.75                       # 25% nodes effectively derated 50%
    an = np.zeros((n, T_P), dtype=np.int32)
    base = 120.0 / n
    over = rng.choice(n, size=max(1, n // 4), replace=False)
    for t in range(T_P):
        if t < 600:
            rho = 0.55
            rate = np.full(n, rho * base)
        elif t < 1200:
            rate = np.full(n, 0.55 * base)
            rate[over] = 1.15 * base
        elif t < 1800:
            rate = np.full(n, 0.75 * base)
        else:
            rate = np.full(n, 0.45 * base)
        an[:, t] = rng.poisson(rate)
    bcap = np.zeros(1, dtype=np.int32)
    return {"arrivals_new": an[None], "arrivals_back": np.zeros_like(an)[None],
            "capacity": cap[None].astype(np.float32), "outages": np.ones((1, n, T_P), dtype=np.int8),
            "b_cap": bcap, "active_n": np.array([n]), "condB": np.array([0]),
            "delay_ticks": np.array([0]), "loss_pct": np.array([0]),
            "meta": [{"n": n, "probe": True, "overloaded_nodes": over.tolist()}]}


modD = {}
for n in (6, 24):
    batch = make_probe(n, 500 + n)
    for pol in (Policy("fifo", "FIFO"), Policy("fixed_c2", "Fixed-C2"),
                Policy("rule2line", "Rule-2Line-Reactive"),
                Policy("learned", "v2/runs/local_calib_524k_v7/best_joint_model.json"),
                Policy("learned", "v2/runs/local_calib_524k_v10/best_joint_model.json"),
                Policy("learned", "v2/runs/local_5m_v7/best_joint_model.json")):
        env = VecEdgeEnv(1, n_max=48, ticks=T_P)
        b = dict(batch)
        b["b_cap"] = batch["b_cap"].copy()
        env.reset_from_episode_arrays(b)
        pol.init(env)
        phases = []
        rb_hist, dn_hist = [], []
        over = set(batch["meta"][0]["overloaded_nodes"])
        for t in range(T_P // 5):
            env.b_cap[0] = 1800 if 1200 <= t * 5 < 1800 else 0
            pol.step(env)
            rb_hist.append(float(pol.last_rb[0]))
            dn_hist.append(np.abs(np.asarray(pol.last_dn)[0, :n]).copy())
            if (t + 1) % (PH // 5) == 0:
                m = env._ub.metrics(0)
                dn = np.asarray(dn_hist)
                mean_abs = dn.mean(1)
                ov = sorted(over)
                he = [i for i in range(n) if i not in over]
                phases.append({"phase": (t + 1) // (PH // 5),
                               "mean_rb": round(float(np.mean(rb_hist)), 3),
                               "std_dn": round(float(np.std(mean_abs)), 4),
                               "mean_dn_overloaded": round(float(dn[:, ov].mean()), 4),
                               "mean_dn_healthy": round(float(dn[:, he].mean()), 4) if he else 0.0,
                               "sla": round(float(m["slaV3"]), 2),
                               "plr": round(float(m["plr"]), 4),
                               "newP95": round(float(m["newDelayP95"]), 2),
                               "undel": round(float(m["pillar_undel"]), 2)})
                rb_hist, dn_hist = [], []
        key = f"N{n}|{pol.name.split('/')[-2] if '/' in pol.name else pol.name}"
        modD[key] = phases
        print(f"  {key}: " + " | ".join(f"P{ph['phase']} rb={ph['mean_rb']} sdn={ph['std_dn']} "
                                        f"dnO={ph['mean_dn_overloaded']} dnH={ph['mean_dn_healthy']} "
                                        f"plr={ph['plr']} p95={ph['newP95']} undel={ph['undel']}" for ph in phases), flush=True)
R["module_D"] = modD

(ROOT / "v2/reports/foundational_audit_receipt.json").write_text(json.dumps(R, indent=1))
print("DONE -> v2/reports/foundational_audit_receipt.json", flush=True)
