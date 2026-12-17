"""Phase 3.5 RL training (primary-owned Stage 2/3): sampler env, gamma=0.995, K=5 primary.

- Training envs: BackfillSchedulingEnv(use_sampler=True) — dynamic N in {4,8,16,32},
  rho_target U(0.45,1.15), Irish train-pool outages (65% indep / 35% correlated),
  DC faulty 75% / steady 25% — all real data from raw_train_cache (Train pools only).
- Checkpoint selection strictly by Validation reward on fixed v35 val episodes
  (val_N6/N32 x derated/faulty), deterministic rollouts. Locked test splits never touched.
- Runs: gate (discrete+continuous balanced K5 seed101, 350k) then sweep (15 runs,
  reusing gate runs when present). Learning curves -> results/rl/learning_curves/.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "env"))
from gym_env import BackfillSchedulingEnv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
VAL_SUBSET = [
    "v35_val_N6_derated/ep000", "v35_val_N6_faulty/ep000",
    "v35_val_N32_derated/ep000", "v35_val_N32_faulty/ep000",
    "v35_val_N6_derated/ep001", "v35_val_N6_faulty/ep001",
    "v35_val_N32_derated/ep001", "v35_val_N32_faulty/ep001",
]


def make_env_fn(rank, mode, macro_k, profile, seed, sampler_kwargs=None):
    kw = sampler_kwargs or {}
    def _init():
        env = BackfillSchedulingEnv(use_sampler=True, mode=mode, macro_k=macro_k, profile=profile,
                                    seed=seed + rank, **kw)
        return Monitor(env)
    return _init


class ValBestCallback(BaseCallback):
    def __init__(self, eval_episodes, run_dir, run_name, eval_freq=50000, mode="discrete_meta",
                 macro_k=5, profile="balanced"):
        super().__init__()
        self.eval_episodes = eval_episodes
        self.run_dir = Path(run_dir); self.run_name = run_name
        self.eval_freq = eval_freq
        self.mode = mode; self.macro_k = macro_k; self.profile = profile
        self.best_reward = -float("inf")
        self._last_eval_t = 0
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.curve_path = self.run_dir / "learning_curve.csv"
        with open(self.curve_path, "w", newline="") as f:
            csv.writer(f).writerow(["timestep", "val_mean_reward", "val_mean_new", "val_mean_back", "best_reward"])

    def _eval_once(self):
        rewards, news, backs = [], [], []
        for ep in self.eval_episodes:
            env = BackfillSchedulingEnv(episode_dir=str(TRACES / ep), mode=self.mode,
                                        macro_k=self.macro_k, profile=self.profile)
            obs, _ = env.reset(seed=0)
            done = False; tot = 0.0
            while not done:
                act, _ = self.model.predict(obs, deterministic=True)
                obs, r, term, trunc, _info = env.step(act)
                tot += r; done = term or trunc
            m = env.sim.metrics()
            rewards.append(tot); news.append(m["newDelayMean"]); backs.append(m["backDelayMean"])
        return float(np.mean(rewards)), float(np.mean(news)), float(np.mean(backs))

    def _on_step(self):
        if self.num_timesteps - self._last_eval_t >= self.eval_freq:
            self._last_eval_t = self.num_timesteps
            vr, vn, vb = self._eval_once()
            with open(self.curve_path, "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, vr, vn, vb, self.best_reward])
            print(f"[val] {self.run_name} t={self.num_timesteps} val_reward={vr:.3f} "
                  f"newMean={vn:.3f} backMean={vb:.3f} best={self.best_reward:.3f}", flush=True)
            if vr > self.best_reward:
                self.best_reward = vr
                self.model.save(str(self.run_dir / "best_model"))
        return True


def train_one(run_name, mode, macro_k, profile, seed, total_steps, device, n_envs=4, ent_coef=None, sampler_kwargs=None):
    run_dir = OUT / run_name
    meta_path = run_dir / "train_meta.json"
    if meta_path.exists() and (run_dir / "best_model.zip").exists():
        old = json.loads(meta_path.read_text())
        if old.get("total_steps") == total_steps and old.get("mode") == mode and old.get("macro_k") == macro_k:
            print(f"[skip-reuse] {run_name} already trained ({old.get('wall_s')}s)", flush=True)
            return old
    run_dir.mkdir(parents=True, exist_ok=True)
    env_fns = [make_env_fn(r, mode, macro_k, profile, seed, sampler_kwargs) for r in range(n_envs)]
    venv = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)
    if ent_coef is None:
        ent_coef = 0.01 if mode == "discrete_meta" else 0.0
    torch.set_num_threads(4)
    model = PPO("MlpPolicy", venv, seed=seed, device=device,
                batch_size=256, n_steps=1024, n_epochs=10, learning_rate=3e-4,
                gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=ent_coef,
                policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh), verbose=0)
    cb = ValBestCallback(VAL_SUBSET, run_dir, run_name, eval_freq=50000, mode=mode, macro_k=macro_k, profile=profile)
    t0 = time.time()
    model.learn(total_timesteps=total_steps, callback=cb)
    wall = time.time() - t0
    model.save(str(run_dir / "final_model"))
    meta = {"run_name": run_name, "mode": mode, "macro_k": macro_k, "profile": profile, "seed": seed,
            "total_steps": total_steps, "device": device, "n_envs": n_envs, "wall_s": wall,
            "gamma": 0.995, "best_val_reward_subset": cb.best_reward, "sampler_kwargs": sampler_kwargs or {}}
    meta_path.write_text(json.dumps(meta, indent=2))
    # also copy learning curve to central curves dir
    (OUT / "learning_curves").mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(run_dir / "learning_curve.csv", OUT / "learning_curves" / f"{run_name}.csv")
    print(f"[done] {run_name} wall={wall:.0f}s steps/s={total_steps/max(1,wall):.0f} best_val={cb.best_reward:.3f}", flush=True)
    venv.close()
    del model
    return meta


SWEEP = []
for prof, tag in [("balanced", "balanced"), ("fresh_priority", "fresh"), ("backfill_priority", "backfill")]:
    for s in (101, 202, 303):
        SWEEP.append((f"meta35_ppo_{tag}_k5_s{s}", "discrete_meta", 5, prof, s))
for s in (101, 202, 303):
    SWEEP.append((f"cont35_ppo_balanced_k5_s{s}", "continuous_rate", 5, "balanced", s))
for s in (101, 202, 303):
    SWEEP.append((f"meta35_ppo_balanced_k10_s{s}", "discrete_meta", 10, "balanced", s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["gate", "sweep"])
    ap.add_argument("--total-steps", type=int, default=350000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--w-sw", type=float, default=None, help="override switch penalty (calibration)")
    ap.add_argument("--alpha-n", type=float, default=None)
    ap.add_argument("--alpha-b", type=float, default=None)
    args = ap.parse_args()
    skw = {}
    if args.w_sw is not None: skw["w_sw"] = args.w_sw
    if args.alpha_n is not None: skw["alpha_n"] = args.alpha_n
    if args.alpha_b is not None: skw["alpha_b"] = args.alpha_b
    if args.run == "gate":
        train_one("meta35_ppo_balanced_k5_s101", "discrete_meta", 5, "balanced", 101,
                  args.total_steps, args.device, args.n_envs, sampler_kwargs=skw or None)
        train_one("cont35_ppo_balanced_k5_s101", "continuous_rate", 5, "balanced", 101,
                  args.total_steps, args.device, args.n_envs, sampler_kwargs=skw or None)
    else:
        for name, mode, k, prof, seed in SWEEP:
            print(f"\n=== TRAIN {name} mode={mode} K={k} profile={prof} seed={seed} ===", flush=True)
            train_one(name, mode, k, prof, seed, args.total_steps, args.device, args.n_envs,
                      sampler_kwargs=skw or None)


if __name__ == "__main__":
    main()