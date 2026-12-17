import argparse, sys
sys.path.insert(0, 'ml')
from train_duel import train_one

SHORT = {'balanced': 'balanced', 'fresh_priority': 'fresh', 'backfill_priority': 'backfill'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='101')
    ap.add_argument('--total-steps', type=int, default=250000)
    ap.add_argument('--profile', default='balanced', choices=list(SHORT.keys()))
    a = ap.parse_args()
    for s in [int(x) for x in a.seeds.split(',') if x.strip()]:
        print(f"\n=== SEED {s} PROFILE {a.profile} ===", flush=True)
        train_one(f"param_edge_{SHORT[a.profile]}_s{s}", "param_edge", s, a.total_steps, 4, deadline_s=2700, profile=a.profile)
    print("SWEEP PART DONE", flush=True)

if __name__ == '__main__':
    main()
