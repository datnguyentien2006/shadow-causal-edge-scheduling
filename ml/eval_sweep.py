"""Phase 4-Train-A 5-seed sweep evaluation (primary-owned).
Per-seed best checkpoint on Validation only (v35 val_N6/N32 x derated/faulty,
Conditions A/B), overall + PLR offline/online split + SLA-v3 pillars +
controllable SLA (slaV3 - 150*plrOffline) + regime-stratified metrics +
param action means by regime.
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ml' / 'env')); sys.path.insert(0, str(ROOT / 'ml'))
from gym_env import BackfillSchedulingEnv  # noqa: E402
import eval_p4prep as P35  # noqa: E402

TRACES = ROOT / 'data' / 'traces'
OUT = ROOT / 'results' / 'rl'
GROUPS = P35.GROUPS
COND_B = P35.COND_B


def regime_at(sim, t):
    tick = max(0, int(round((t - 0.001) / 0.1)))
    try: toks = sim.tokens_for_tick(tick)
    except Exception: toks = 120
    brown = toks < 60
    storm = False
    for e in sim.edges:
        lu = e.get('last_up_time', float('nan'))
        if lu == lu and 0.0 <= t - lu <= 5.0 and len(e['back_q']) > 0:
            storm = True; break
    if storm and brown: return 'compound'
    if storm: return 'reconnect_storm'
    if brown: return 'dc_brownout'
    return 'normal'


def pillars(m):
    back_del = m['delivBack'] / max(1, m['genBack'])
    fresh = m['newDelayMean'] / 0.5 + m.get('newDelayP95', 0.0) / 2.0 + 25.0 * m.get('freshSloMissRate', 0.0)
    back = m['backDelayMean'] / 30.0 + m.get('backDelayP95', 0.0) / 60.0 + m.get('drainMean', 0.0) / 30.0
    return {
        'freshPillar': fresh, 'backPillar': back,
        'plrOfflinePillar': 150.0 * m.get('plrOffline', 0.0),
        'plrOnlinePillar': 150.0 * m.get('plrOnline', 0.0),
        'undeliveredPillar': 50.0 * (1.0 - back_del),
        'backDelivered': back_del,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--weights', default='best_model')
    ap.add_argument('--resume', action='store_true', help='append missing (episode,condition) rows to existing CSV')
    ap.add_argument('--run-dir', default='', help='run dir under results/rl (default param_edge_balanced_s{seed})')
    ap.add_argument('--out-prefix', default='v35_sweep4', help='output CSV prefix')
    ap.add_argument('--profile', default='balanced', help='env reward profile')
    ap.add_argument('--ablation', default='', help='obs ablation: nohist|nooutage|nooccobs (default none)')
    ap.add_argument('--mode', default='param_edge', help='env mode (default param_edge)')
    a = ap.parse_args()
    from stable_baselines3 import PPO
    run_dir = a.run_dir or f'param_edge_balanced_s{a.seed}'
    model = PPO.load(str(OUT / run_dir / (a.weights + '.zip')), device='cpu')
    tag = run_dir + '_' + a.weights
    out_path = OUT / ('%s_s%d_%s.csv' % (a.out_prefix, a.seed, a.weights))
    rows = []
    done_keys = set()
    if a.resume and out_path.exists():
        with open(out_path, newline='') as _f:
            _rd = csv.DictReader(_f); _fields = _rd.fieldnames
            for _r in _rd: done_keys.add((_r['episode'], _r['condition']))
        rows = [None] * len(done_keys)
        out_f = open(out_path, 'a', newline='')
        writer = csv.DictWriter(out_f, fieldnames=list(_fields))
        print('[sweep-eval] resume: %d rows already done' % len(done_keys), flush=True)
    else:
        out_f = open(out_path, 'w', newline='')
        writer = None
    for group in GROUPS:
        for ep in sorted(str(p) for p in (TRACES / group).glob('ep*') if p.is_dir()):
            obe = {}
            with open(Path(ep) / 'outages.csv', newline='') as f:
                for r in csv.DictReader(f):
                    obe.setdefault(int(r['edge_id']), []).append((int(r['t_start_tick']) * 0.1, int(r['t_end_tick']) * 0.1))
            for cond, kw in [('A', {}), ('B', COND_B)]:
                if (group + '/' + Path(ep).name, cond) in done_keys:
                    continue
                env = BackfillSchedulingEnv(episode_dir=ep, mode=a.mode, macro_k=5, profile=a.profile, ablation=(a.ablation or None), **kw)
                obs, _ = env.reset(seed=0)
                done = False; tot = 0.0
                act_by_regime = defaultdict(list)
                while not done:
                    reg = regime_at(env.sim, env.sim.now)
                    act, _ = model.predict(obs, deterministic=True)
                    arr = np.asarray(act).reshape(-1)
                    act_by_regime[reg].append(([float(x) for x in arr[:3]] + [0.0, 0.0, 0.0])[:3])
                    obs, r, term, trunc, _i = env.step(act); tot += r; done = term or trunc
                m = env.sim.metrics()
                pil = pillars(m)
                regm = P35.stratified_metrics(env.sim, obe)
                row = {'seed': a.seed, 'weights': a.weights, 'group': group,
                       'episode': group + '/' + Path(ep).name, 'condition': cond,
                       'slaV3': m.get('slaV3'), 'slaV3Controllable': m.get('slaV3Controllable'),
                       'freshPillar': pil['freshPillar'], 'backPillar': pil['backPillar'],
                       'plrOfflinePillar': pil['plrOfflinePillar'], 'plrOnlinePillar': pil['plrOnlinePillar'],
                       'undeliveredPillar': pil['undeliveredPillar'],
                       'newDelayMean': m['newDelayMean'], 'newDelayP95': m.get('newDelayP95'),
                       'backDelayMean': m['backDelayMean'], 'backDelayP95': m.get('backDelayP95'),
                       'drainMean': m.get('drainMean'), 'backlogPeak': m['backlogPeak'],
                       'freshSloMissRate': m.get('freshSloMissRate'),
                       'plr': m.get('plr', 0.0), 'plrOffline': m.get('plrOffline', 0.0), 'plrOnline': m.get('plrOnline', 0.0),
                       'goodput': m.get('goodput', 0.0), 'backDelivered': pil['backDelivered'],
                       'reward_sum': tot,
                       'act_by_regime': json.dumps({k: [float(np.mean([x[i] for x in v])) for i in range(3)] for k, v in act_by_regime.items()}),
                       'regimes': json.dumps(regm)}
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(out_f, fieldnames=list(row.keys())); writer.writeheader()
                writer.writerow(row); out_f.flush()
                print('[sweep-eval] s%d %s cond=%s slaV3=%.2f' % (a.seed, row['episode'], cond, row['slaV3']), flush=True)
    out_f.close()
    print('wrote', out_path, len(rows), flush=True)


if __name__ == '__main__':
    main()
