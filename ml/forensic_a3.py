"""Phase 4-Train-A3 Step-1 forensic (primary-owned, Validation only).
Frozen A2 seed101 best checkpoint, Condition B only:
 - counterfactual beta_occ overrides {learned, .25, .5, .75, 1.0} at learned rb/beta_age
 - rb offsets {+.05,+.10,+.15} with beta_occ=0.8
 - urgency-first allocation (occ-desc cap-fill, learned rb, Python path subclass)
 - Qn/Qb online-drop composition on derated-B subset (IdentityPolicy python path +
   _record_drop_split frame wrapper capturing queue lens at drop moments)
Episodes: val_N6/N32 x derated/faulty eps000-009 (40 eps) unless noted.
"""
import csv, inspect, sys
from collections import defaultdict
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
EPS = ['ep%03d' % i for i in range(10)]
OUT = ROOT / 'results' / 'rl'


class UrgencyPolicy(ParamEdgePolicy):
    """Forensic only: quota allocated occ-desc cap-fill (ignores bo/ba), rest = base phases."""
    def allocate(self, now, tokens, views, sink, ctx):
        tok = int(tokens)
        if tok <= 0:
            return
        quota = max(0, min(tok, int(np.floor(self.rb * tok + 0.5))))
        cap = 0
        if isinstance(ctx, dict):
            cap = int(ctx.get('edge_buffer_capacity', 0) or 0)
        if cap <= 0:
            for v in views:
                _c = getattr(getattr(v, 'sim', None), 'edge_buffer_capacity', 0) or 0
                if _c:
                    cap = int(_c); break
        cands = [v for v in views if v.connected() and int(v.backCount()) > 0]
        def occ_of(v):
            bc = int(v.backCount())
            return (bc / float(cap)) if cap > 0 else (bc / 1200.0)
        cands.sort(key=lambda v: (-occ_of(v), int(v.idx)))
        granted_back = 0
        rem_q = quota
        for v in cands:
            if rem_q <= 0:
                break
            a = min(int(v.backCount()), rem_q)
            if a > 0:
                sink.grant(int(v.idx), False, int(a))
                granted_back += int(a); rem_q -= int(a)
        rem = tok - granted_back
        granted_new = 0
        if rem > 0:
            granted_new = drain_oldest_global(views, sink, rem, 'NEW')
        rem2 = tok - granted_back - int(granted_new)
        if rem2 > 0:
            drain_oldest_global(views, sink, rem2, 'BACK')


class IdentityPolicy(ParamEdgePolicy):
    pass


def pillars(m):
    back_del = m['delivBack'] / max(1, m['genBack'])
    return {
        'freshPillar': m['newDelayMean'] / 0.5 + m.get('newDelayP95', 0.0) / 2.0 + 25.0 * m.get('freshSloMissRate', 0.0),
        'backPillar': m['backDelayMean'] / 30.0 + m.get('backDelayP95', 0.0) / 60.0 + m.get('drainMean', 0.0) / 30.0,
        'plrOfflinePillar': 150.0 * m.get('plrOffline', 0.0),
        'plrOnlinePillar': 150.0 * m.get('plrOnline', 0.0),
        'undeliveredPillar': 50.0 * (1.0 - back_del),
    }


def rollout(model, ep_dir, transform=None, policy_factory=None):
    env = BackfillSchedulingEnv(episode_dir=ep_dir, mode='param_edge', macro_k=5, profile='balanced', **COND_B)
    if policy_factory is not None:
        env._param_edge_policy = policy_factory()
    obs, _ = env.reset(seed=0)
    if policy_factory is not None:
        env.sim._kernel_active = False
        for _k, _v in list(vars(env.sim).items()):
            if (_k.endswith('_snap') or _k == 'recent_deliveries') and isinstance(_v, np.ndarray):
                setattr(env.sim, _k, _v.tolist())
    occ_series = [float(obs[51])]
    raw_bo, applied_bo, applied_rb = [], [], []
    done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        arr = np.asarray(act).reshape(-1).astype(float).copy()
        raw_bo.append(float(arr[1]))
        if transform is not None:
            arr = transform(arr)
        applied_rb.append(float(arr[0])); applied_bo.append(float(arr[1]))
        obs, r, term, trunc, _i = env.step(arr)
        occ_series.append(float(obs[51]))
        done = term or trunc
    m = env.sim.metrics()
    pil = pillars(m)
    row = {'slaV3': m.get('slaV3'), 'slaV3Controllable': m.get('slaV3Controllable'),
           'plrOffline': m.get('plrOffline', 0.0), 'plrOnline': m.get('plrOnline', 0.0),
           'occObsMean': float(np.mean(occ_series)), 'occObsMax': float(np.max(occ_series)),
           'fracMacroOcc85': float(np.mean([1.0 if x > 0.85 else 0.0 for x in occ_series])),
           'rawBoMean': float(np.mean(raw_bo)), 'appliedBoMean': float(np.mean(applied_bo)),
           'appliedRbMean': float(np.mean(applied_rb)), 'engine': ('python-forced-subclass' if policy_factory is not None else getattr(env, 'engine_path', '?')),
           'packetTtl': getattr(env.sim, 'packet_ttl_s', None), **pil}
    return row


def summarize(rows, label):
    import statistics as st
    def mean_of(rs, k): return st.mean([float(r[k]) for r in rs]) if rs else float('nan')
    parts = []
    for sub, rs in [('allB', rows), ('deratedB', [r for r in rows if 'derated' in r['group']]), ('faultyB', [r for r in rows if 'faulty' in r['group']])]:
        parts.append('%s sla %.2f fresh %.2f onP %.2f undel %.2f' % (sub, mean_of(rs, 'slaV3'), mean_of(rs, 'freshPillar'), mean_of(rs, 'plrOnlinePillar'), mean_of(rs, 'undeliveredPillar')))
    print('%-18s %s | occMax %.2f frac85 %.3f rawBo %.3f eng %s' % (label, ' | '.join(parts), mean_of(rows, 'occObsMax'), mean_of(rows, 'fracMacroOcc85'), mean_of(rows, 'rawBoMean'), rows[0].get('engine', '?') if rows else ''), flush=True)


def main():
    model = PPO.load(str(CKPT), device='cpu')
    eps = []
    for g in GROUPS:
        for e in EPS:
            eps.append((g, str(TRACES / g / e)))
    variants = [
        ('base', None, None),
        ('bo0.25', lambda a: np.array([a[0], 0.25, a[2]]), None),
        ('bo0.50', lambda a: np.array([a[0], 0.50, a[2]]), None),
        ('bo0.75', lambda a: np.array([a[0], 0.75, a[2]]), None),
        ('bo1.00', lambda a: np.array([a[0], 1.00, a[2]]), None),
        ('bo0.8_rb+05', lambda a: np.array([min(1.0, a[0] + 0.05), 0.8, a[2]]), None),
        ('bo0.8_rb+10', lambda a: np.array([min(1.0, a[0] + 0.10), 0.8, a[2]]), None),
        ('bo0.8_rb+15', lambda a: np.array([min(1.0, a[0] + 0.15), 0.8, a[2]]), None),
        ('urgency_first', None, lambda: UrgencyPolicy(0.5, 0.0, 0.0)),
    ]
    all_rows = []
    _csv_f = open(OUT / 'v35_a3_forensic.csv', 'w', newline='')
    _csv_w = None
    for name, tf, pf in variants:
        rows = []
        for g, ep in eps:
            r = rollout(model, ep, tf, pf)
            r.update({'variant': name, 'group': g, 'episode': g + '/' + Path(ep).name})
            rows.append(r); all_rows.append(r)
            if _csv_w is None:
                _csv_w = csv.DictWriter(_csv_f, fieldnames=list(r.keys())); _csv_w.writeheader()
            _csv_w.writerow(r); _csv_f.flush()
            print('[forensic] %s %s sla %.2f' % (name, r['episode'], r['slaV3']), flush=True)
        summarize(rows, name)
    _csv_f.close()
    print('wrote forensic csv', len(all_rows), flush=True)

    # --- Qn/Qb composition on derated-B subset, IdentityPolicy python path ---
    tally = {'online_sendup': 0, 'online_sendup_nq': 0.0, 'online_sendup_bq': 0.0,
             'offline_sendup': 0, 'ttl_online': 0, 'ttl_offline': 0}
    orig = TwinSim._record_drop_split
    def wrap(self, count, link_up):
        fr = inspect.currentframe().f_back
        site = fr.f_code.co_name
        ed = fr.f_locals.get('ed')
        if count:
            if site == '_on_sendup':
                if link_up:
                    tally['online_sendup'] += count
                    if ed is not None:
                        tally['online_sendup_nq'] += len(ed['new_q']) * count
                        tally['online_sendup_bq'] += len(ed['back_q']) * count
                else:
                    tally['offline_sendup'] += count
            elif site == '_expire_ttl':
                tally['ttl_online' if link_up else 'ttl_offline'] += count
        return orig(self, count, link_up)
    TwinSim._record_drop_split = wrap
    try:
        qrows = []
        _q_f = open(OUT / 'v35_a3_qnqb.csv', 'w', newline='')
        _q_w = None
        for g in ('v35_val_N6_derated', 'v35_val_N32_derated'):
            for e in EPS:
                before = dict(tally)
                r = rollout(model, str(TRACES / g / e), None, lambda: IdentityPolicy(0.5, 0.0, 0.0))
                d = {k: tally[k] - before[k] for k in tally}
                r.update({'variant': 'identity_qnqb', 'group': g, 'episode': g + '/' + e, **{'qnqb_' + k: v for k, v in d.items()}})
                qrows.append(r)
                if _q_w is None:
                    _q_w = csv.DictWriter(_q_f, fieldnames=list(r.keys())); _q_w.writeheader()
                _q_w.writerow(r); _q_f.flush()
                print('[qnqb] %s sla %.2f onlineSendup %d ttlOn %d ttlOff %d' % (r['episode'], r['slaV3'], d['online_sendup'], d['ttl_online'], d['ttl_offline']), flush=True)
    finally:
        TwinSim._record_drop_split = orig
    _q_f.close()
    n = max(1, tally['online_sendup'])
    print('QNQB SUMMARY packetTtl=%s online_sendup=%d avg_new_q_at_online_drop=%.1f avg_back_q=%.1f offline_sendup=%d ttl_online=%d ttl_offline=%d' % (
        qrows[0].get('packetTtl'), tally['online_sendup'], tally['online_sendup_nq'] / n, tally['online_sendup_bq'] / n,
        tally['offline_sendup'], tally['ttl_online'], tally['ttl_offline']), flush=True)
    print('FORENSIC DONE', flush=True)


if __name__ == '__main__':
    main()
