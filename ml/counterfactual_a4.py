"""Phase 4-Train-A4 Step-1 counterfactual (primary-owned, Validation only).
Frozen A3 seed101 best checkpoint. Variants (beta_occ learned / forced 0.5 / 1.0):
 base (kernel, current additive allocator), Cand1 two-stage occ-rescue Qn + earliest-age,
 Cand2 weighted-proportional Qn (1+4*age_n + bo*40*occ_total^4). Eps000-004 x 4 groups x conds A/B.
Plus DPP-buf cadence check: per-tick (10Hz) vs macro-hold s (2Hz) on CondB eps000-002.
BACK phase for Cand1/Cand2 = exact base allocator replayed via capture sink (prefix grants).
"""
import csv, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ml' / 'env')); sys.path.insert(0, str(ROOT / 'ml'))
from gym_env import BackfillSchedulingEnv  # noqa: E402
import eval_p4prep as P35  # noqa: E402
from backfill_twin import ParamEdgePolicy, TwinSim, drain_oldest_global  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

COND_B = P35.COND_B
TRACES = ROOT / 'data' / 'traces'
CKPT = ROOT / 'results' / 'rl' / 'param_edge_balanced_s101' / 'best_model.zip'
GROUPS = ['v35_val_N6_derated', 'v35_val_N6_faulty', 'v35_val_N32_derated', 'v35_val_N32_faulty']
EPS = ['ep%03d' % i for i in range(5)]
OUT = ROOT / 'results' / 'rl'


class CapSink:
    def __init__(self): self.calls = []
    def grant(self, edge_index, is_new, count): self.calls.append((int(edge_index), bool(is_new), int(count)))


def resolve_cap(views, ctx):
    cap = 0
    if isinstance(ctx, dict):
        cap = int(ctx.get('edge_buffer_capacity', 0) or 0)
    if cap <= 0:
        for v in views:
            _c = getattr(getattr(v, 'sim', None), 'edge_buffer_capacity', 0) or 0
            if _c:
                cap = int(_c); break
    return cap


def alloc_seq(weights, quota, caps):
    n = len(weights); alloc = [0] * n
    if quota <= 0 or n == 0:
        return alloc
    sw = float(sum(weights))
    if sw <= 0.0:
        weights = [1.0] * n; sw = float(n)
    for i in range(n):
        raw = quota * weights[i] / sw
        b = int(math.floor(raw))
        alloc[i] = b if b < caps[i] else caps[i]
    rem = quota - sum(alloc)
    idx = 0; guard = 0
    while rem > 0 and guard < 10000000:
        i = idx % n
        if alloc[i] < caps[i]:
            alloc[i] += 1; rem -= 1
        idx += 1; guard += 1
        if all(alloc[j] >= caps[j] for j in range(n)):
            break
    return alloc


def back_prefix(self, now, tokens, views, sink, ctx):
    cap_sink = CapSink()
    ParamEdgePolicy.allocate(self, now, tokens, views, cap_sink, ctx)
    granted_back = 0
    for idx, is_new, cnt in cap_sink.calls:
        if is_new:
            break
        sink.grant(idx, False, cnt); granted_back += cnt
    return granted_back


class Cand1Policy(ParamEdgePolicy):
    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        granted_back = back_prefix(self, now, tokens, views, sink, ctx)
        R = tok - granted_back
        granted_new = 0
        if R > 0:
            cap = resolve_cap(views, ctx)
            elig = [v for v in views if v.connected() and int(v.newCount()) > 0]
            if cap > 0 and elig:
                occs = {int(v.idx): (int(v.newCount()) + int(v.backCount())) / float(cap) for v in elig}
                max_occ = max(occs.values())
                frac = min(0.85, self.beta_occ * max_occ * max_occ)
                rescue_quota = int(frac * R)
                rescue = [v for v in elig if occs[int(v.idx)] > 0.60]
                if rescue_quota > 0 and rescue:
                    w = []
                    for v in rescue:
                        o = occs[int(v.idx)]; w.append(o * o * o * o)
                    allocs = alloc_seq(w, rescue_quota, [int(v.newCount()) for v in rescue])
                    for v, a in zip(rescue, allocs):
                        if a > 0:
                            sink.grant(int(v.idx), True, int(a)); granted_new += int(a)
            rem = R - granted_new
            if rem > 0:
                granted_new += int(drain_oldest_global(views, sink, rem, 'NEW'))
        left = tok - granted_back - granted_new
        if left > 0:
            drain_oldest_global(views, sink, left, 'BACK')


class Cand2Policy(ParamEdgePolicy):
    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        granted_back = back_prefix(self, now, tokens, views, sink, ctx)
        R = tok - granted_back
        granted_new = 0
        if R > 0:
            cap = resolve_cap(views, ctx)
            elig = [v for v in views if v.connected() and int(v.newCount()) > 0]
            if elig:
                w = []; caps = []
                for v in elig:
                    tn = v.newHeadGenTime()
                    age_n = 0.0 if tn is None else max(0.0, float(now) - float(tn))
                    if cap > 0:
                        o = (int(v.newCount()) + int(v.backCount())) / float(cap)
                    else:
                        o = 0.0
                    w.append((1.0 + 4.0 * age_n) + self.beta_occ * 40.0 * o * o * o * o)
                    caps.append(int(v.newCount()))
                allocs = alloc_seq(w, R, caps)
                for v, a in zip(elig, allocs):
                    if a > 0:
                        sink.grant(int(v.idx), True, int(a)); granted_new += int(a)
        left = tok - granted_back - granted_new
        if left > 0:
            drain_oldest_global(views, sink, left, 'BACK')


def pillars(m):
    back_del = m['delivBack'] / max(1, m['genBack'])
    return {
        'freshPillar': m['newDelayMean'] / 0.5 + m.get('newDelayP95', 0.0) / 2.0 + 25.0 * m.get('freshSloMissRate', 0.0),
        'backPillar': m['backDelayMean'] / 30.0 + m.get('backDelayP95', 0.0) / 60.0 + m.get('drainMean', 0.0) / 30.0,
        'plrOfflinePillar': 150.0 * m.get('plrOffline', 0.0),
        'plrOnlinePillar': 150.0 * m.get('plrOnline', 0.0),
        'undeliveredPillar': 50.0 * (1.0 - back_del),
    }


def rollout(model, ep_dir, cond, transform=None, policy_factory=None):
    kw = COND_B if cond == 'B' else {}
    env = BackfillSchedulingEnv(episode_dir=ep_dir, mode='param_edge', macro_k=5, profile='balanced', **kw)
    if policy_factory is not None:
        env._param_edge_policy = policy_factory()
    obs, _ = env.reset(seed=0)
    if policy_factory is not None:
        env.sim._kernel_active = False
        for _k, _v in list(vars(env.sim).items()):
            if (_k.endswith('_snap') or _k == 'recent_deliveries') and isinstance(_v, np.ndarray):
                setattr(env.sim, _k, _v.tolist())
    applied_bo = []
    done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        arr = np.asarray(act).reshape(-1).astype(float).copy()
        if transform is not None:
            arr = transform(arr)
        applied_bo.append(float(arr[1]))
        obs, r, term, trunc, _i = env.step(arr)
        done = term or trunc
    m = env.sim.metrics()
    row = {'slaV3': m.get('slaV3'), 'slaV3Controllable': m.get('slaV3Controllable'),
           'plrOffline': m.get('plrOffline', 0.0), 'plrOnline': m.get('plrOnline', 0.0),
           'appliedBoMean': float(np.mean(applied_bo)) if applied_bo else 0.0,
           'engine': ('python-forced-subclass' if policy_factory is not None else getattr(env, 'engine_path', '?')),
           **pillars(m)}
    return row


class MacroHoldDppBuf:
    key = 'lyapunov_dpp_buf_hold5'
    def __init__(self):
        self.counter = 0; self.s_hold = 0.05
    def _compute_s(self, now, views):
        sqn = sqb = 0; age_n = age_b = 0.0; max_occ = 0.0
        for v in views:
            if not v.connected():
                continue
            sqn += v.newCount(); sqb += v.backCount()
            tn = v.newHeadGenTime(); tb = v.backHeadGenTime()
            if tn is not None: age_n = max(age_n, now - tn)
            if tb is not None: age_b = max(age_b, now - tb)
            cap = getattr(getattr(v, 'sim', None), 'edge_buffer_capacity', 0) or 0
            if cap and cap > 0:
                max_occ = max(max_occ, v.backCount() / float(cap))
        C = 1200.0
        p_new = sqn / C + np.log1p(age_n)
        p_back = sqb / C + np.log1p(age_b) + 5.0 * max_occ
        return float(np.clip(p_back / (p_back + p_new + 1e-9), 0.05, 1.0)) if (p_back + p_new) > 0 else 0.05
    def allocate(self, now, tokens, views, sink, ctx):
        if self.counter % 5 == 0:
            self.s_hold = self._compute_s(now, views)
        self.counter += 1
        tok = int(tokens)
        if tok <= 0:
            return
        q = min(int(np.floor(self.s_hold * tok + 0.5)), tok)
        gb = drain_oldest_global(views, sink, q, 'BACK')
        rem = tok - gb
        if rem > 0:
            drain_oldest_global(views, sink, rem, 'NEW')


def summarize(rows, label):
    import statistics as st
    def mo(rs, k): return st.mean([float(r[k]) for r in rs]) if rs else float('nan')
    a = [r for r in rows if r['cond'] == 'A']; b = [r for r in rows if r['cond'] == 'B']
    bd = [r for r in b if 'derated' in r['group']]; bf = [r for r in b if 'faulty' in r['group']]
    print('%-14s A %.2f | B %.2f derB %.2f fauB %.2f | freshB %.2f onPB %.2f undelB %.2f | eng %s' % (
        label, mo(a, 'slaV3'), mo(b, 'slaV3'), mo(bd, 'slaV3'), mo(bf, 'slaV3'),
        mo(b, 'freshPillar'), mo(b, 'plrOnlinePillar'), mo(b, 'undeliveredPillar'), rows[0].get('engine', '?') if rows else ''), flush=True)


def main():
    model = PPO.load(str(CKPT), device='cpu')
    eps = [(g, str(TRACES / g / e)) for g in GROUPS for e in EPS]
    def bo(v):
        return lambda a: np.array([a[0], v, a[2]])
    variants = [
        ('base', None, None),
        ('base_bo0.5', bo(0.5), None),
        ('base_bo1.0', bo(1.0), None),
        ('c1', None, lambda: Cand1Policy(0.5, 0.0, 0.0)),
        ('c1_bo0.5', bo(0.5), lambda: Cand1Policy(0.5, 0.0, 0.0)),
        ('c1_bo1.0', bo(1.0), lambda: Cand1Policy(0.5, 0.0, 0.0)),
        ('c2', None, lambda: Cand2Policy(0.5, 0.0, 0.0)),
        ('c2_bo0.5', bo(0.5), lambda: Cand2Policy(0.5, 0.0, 0.0)),
        ('c2_bo1.0', bo(1.0), lambda: Cand2Policy(0.5, 0.0, 0.0)),
    ]
    out_f = open(OUT / 'v35_a4_counterfactual.csv', 'w', newline='')
    wr = None
    by_variant = {}
    for name, tf, pf in variants:
        rows = []
        for g, ep in eps:
            for cond in ('A', 'B'):
                r = rollout(model, ep, cond, tf, pf)
                r.update({'variant': name, 'cond': cond, 'group': g, 'episode': g + '/' + Path(ep).name})
                rows.append(r)
                if wr is None:
                    wr = csv.DictWriter(out_f, fieldnames=list(r.keys())); wr.writeheader()
                wr.writerow(r); out_f.flush()
                print('[cf] %s %s cond=%s sla %.2f' % (name, r['episode'], cond, r['slaV3']), flush=True)
        by_variant[name] = rows
        summarize(rows, name)
    out_f.close()
    # C1 Cond-A identity check vs base (per ep-cond sla diffs)
    base_map = {(r['episode'], r['cond']): float(r['slaV3']) for r in by_variant['base']}
    for vname in ('c1', 'c2'):
        diffs = [abs(float(r['slaV3']) - base_map[(r['episode'], r['cond'])]) for r in by_variant[vname] if r['cond'] == 'A']
        print('IDENTITY %s vs base CondA max|sla diff| = %.3e (n=%d)' % (vname, max(diffs) if diffs else -1, len(diffs)), flush=True)
    # DPP cadence check (CondB, eps000-002)
    from eval_p4diag import DppBufPolicy  # noqa: E402
    for label, pol in [('dppbuf_10hz', DppBufPolicy()), ('dppbuf_2hz_hold', MacroHoldDppBuf())]:
        vals = []
        for g in ('v35_val_N6_derated', 'v35_val_N6_faulty', 'v35_val_N32_derated', 'v35_val_N32_faulty'):
            for e in EPS[:3]:
                sim = TwinSim(str(TRACES / g / e), **COND_B)
                m = sim.run_to_end(pol)
                vals.append(float(m['slaV3']))
                print('[cadence] %s %s/%s sla %.2f' % (label, g, e, m['slaV3']), flush=True)
        print('CADENCE %s CondB mean %.2f (n=%d)' % (label, float(np.mean(vals)), len(vals)), flush=True)
    print('COUNTERFACTUAL DONE', flush=True)


if __name__ == '__main__':
    main()
