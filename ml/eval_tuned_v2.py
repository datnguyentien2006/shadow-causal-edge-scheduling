import csv, sys
from pathlib import Path
sys.path.insert(0, 'ml')
import eval_p4prep as E

cfg = (E.OUT / 'tuned_best_config.txt').read_text().strip()
print('tuned config (v2):', cfg, flush=True)
out = E.OUT / 'v35_tuned_v2.csv'
rows = []
for group in E.GROUPS:
    eps = sorted(str(p) for p in (E.TRACES / group).glob('ep*') if p.is_dir())
    for ep in eps:
        for cond in ('A', 'B'):
            sim, m, wall = E.run_one(ep, cfg, cond)
            bd = m['delivBack'] / max(1, m['genBack'])
            rows.append({'model': 'tuned_heuristic_v2', 'group': group, 'episode': group + '/' + Path(ep).name,
                         'condition': cond, 'policy_key': cfg, 'slaV2': m.get('slaV2', float('nan')),
                         'newDelayMean': m['newDelayMean'], 'newDelayP95': m.get('newDelayP95', 0),
                         'backDelayMean': m['backDelayMean'], 'backDelayP95': m.get('backDelayP95', 0),
                         'drainMean': m.get('drainMean', 0), 'backlogPeak': m['backlogPeak'],
                         'plr': m.get('plr', 0.0), 'goodput': m.get('goodput', 0.0), 'backDelivered': bd,
                         'wall_s': round(wall, 2)})
            print('eval', group, Path(ep).name, cond, 'slaV2', round(rows[-1]['slaV2'], 1), flush=True)
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('wrote', out, len(rows))