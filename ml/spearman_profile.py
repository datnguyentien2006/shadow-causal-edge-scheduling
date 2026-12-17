"""Train-B per-profile Spearman check (primary-owned, Validation only).
For each profile: discrete statics (all env discrete actions) x val_N6_derated eps000-009
x conds A/B, env profile=<p> macro_k=5. rho(return, -SLA_profile) pooled + per-cond.
SLA_profile = w_new*freshComp + w_back*backComp + 150*plr + 50*(1-backDelivered).
"""
import argparse, csv, sys
from pathlib import Path
import numpy as np
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ml' / 'env')); sys.path.insert(0, str(ROOT / 'ml'))
from gym_env import BackfillSchedulingEnv, PROFILES  # noqa: E402
import eval_p4prep as P35  # noqa: E402

TRACES = ROOT / 'data' / 'traces'
COND_B = P35.COND_B


def sla_profile(m, pname):
    w = PROFILES[pname]
    fresh = m['newDelayMean'] / 0.5 + m.get('newDelayP95', 0.0) / 2.0 + 25.0 * m.get('freshSloMissRate', 0.0)
    back = m['backDelayMean'] / 30.0 + m.get('backDelayP95', 0.0) / 60.0 + m.get('drainMean', 0.0) / 30.0
    bd = m['delivBack'] / max(1, m['genBack'])
    return w['w_new'] * fresh + w['w_back'] * back + 150.0 * m.get('plr', 0.0) + 50.0 * (1.0 - bd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profiles', default='fresh_priority,backfill_priority')
    a = ap.parse_args()
    # discover discrete action count
    env0 = BackfillSchedulingEnv(episode_dir=str(TRACES / 'v35_val_N6_derated' / 'ep000'), mode='discrete_meta', macro_k=5)
    n_act = int(env0.action_space.n)
    print('discrete actions:', n_act, flush=True)
    del env0
    for pname in [x.strip() for x in a.profiles.split(',') if x.strip()]:
        rows = []
        for cond, kw in [('A', {}), ('B', COND_B)]:
            for epi in range(10):
                ep = str(TRACES / 'v35_val_N6_derated' / ('ep%03d' % epi))
                for act in range(n_act):
                    env = BackfillSchedulingEnv(episode_dir=ep, mode='discrete_meta', macro_k=5, profile=pname, **kw)
                    obs, _ = env.reset(seed=0); done = False; tot = 0.0
                    while not done:
                        obs, r, term, trunc, _i = env.step(act); tot += float(r); done = term or trunc
                    m = env.sim.metrics()
                    rows.append({'profile': pname, 'cond': cond, 'episode': 'ep%03d' % epi, 'action': act,
                                 'return': tot, 'sla_profile': sla_profile(m, pname), 'slaV3': m.get('slaV3')})
                    print('[spearman] %s cond%s ep%03d act%d ret %.2f slaP %.2f' % (pname, cond, epi, act, tot, rows[-1]['sla_profile']), flush=True)
        out = ROOT / 'results' / 'rl' / ('spearman_profile_%s.csv' % pname)
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        for label, rs in [('pool', rows)] + [(c, [r for r in rows if r['cond'] == c]) for c in ('A', 'B')]:
            rho = float(sstats.spearmanr([r['return'] for r in rs], [-r['sla_profile'] for r in rs]).statistic)
            print('RHO %s %s = %.6f (n=%d)' % (pname, label, rho, len(rs)), flush=True)
    print('SPEARMAN PROFILES DONE', flush=True)


if __name__ == '__main__':
    main()
