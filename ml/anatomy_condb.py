import csv, sys
sys.path.insert(0, 'ml/env'); sys.path.insert(0, 'ml')
import eval_p4prep as P35
from eval_p4diag import DppBufPolicy
from backfill_twin import TwinSim, make_policy
from gym_env import BackfillSchedulingEnv
from pathlib import Path
import numpy as np

COND_B = P35.COND_B
rows = []
eps = []
for g in ['v35_val_N6_faulty', 'v35_val_N32_faulty']:
    eps += sorted(str(p) for p in (Path('data/traces') / g).glob('ep*') if p.is_dir())
# twin policies
for ep in eps:
    for name, pol in [('lyapunov_dpp', P35.LyapunovDPPPolicy()), ('lyapunov_dpp_buf', DppBufPolicy()), ('rl_25', make_policy('rl_25'))]:
        sim = TwinSim(ep, **COND_B)
        m = sim.run_to_end(pol)
        rows.append({'model': name, 'episode': Path(ep).parent.name + '/' + Path(ep).name, **{k: m.get(k) for k in ['slaV3','slaV3Controllable','freshSloMissRate','newDelayMean','newDelayP95','backDelayMean','backDelayP95','drainMean','plr','plrOffline','plrOnline','backDelivered']}})
        print(name, rows[-1]['episode'], round(m['slaV3'],2), 'plrOff', round(m.get('plrOffline',0),4), 'plrOn', round(m.get('plrOnline',0),4), flush=True)
# param-edge env rollouts
from stable_baselines3 import PPO
model = PPO.load('results/rl/duel_paramedge_k5_s101/best_model.zip', device='cpu')
for ep in eps:
    env = BackfillSchedulingEnv(episode_dir=ep, mode='param_edge', macro_k=5, profile='balanced', **COND_B)
    obs, _ = env.reset(seed=0); done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, _i = env.step(act); done = term or trunc
    m = env.sim.metrics()
    rows.append({'model': 'param_edge_s101', 'episode': Path(ep).parent.name + '/' + Path(ep).name, **{k: m.get(k) for k in ['slaV3','slaV3Controllable','freshSloMissRate','newDelayMean','newDelayP95','backDelayMean','backDelayP95','drainMean','plr','plrOffline','plrOnline','backDelivered']}})
    print('param_edge_s101', rows[-1]['episode'], round(m['slaV3'],2), 'plrOff', round(m.get('plrOffline',0),4), 'plrOn', round(m.get('plrOnline',0),4), flush=True)
with open('results/rl/v35_condb_anatomy.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('wrote', len(rows))