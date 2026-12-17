"""Phase 4-Duel 1-seed trainings (primary-owned, sequential).
Meta-PPO-6 (discrete 6 actions) and Param-Edge-PPO (3D continuous), balanced, K=5,
gamma=0.995, seed=101, 250k macro-steps each, SubprocVecEnv(4), sampler envs
(80% imperfect / 20% ideal, dynamic N in {4,8,16,32}). Watchdog: per-run deadline (Train-A2 sweep: 2700s).
Checkpoint selection by joint validation SLA_v3 (0.4*CondA + 0.6*CondB) on fixed v35 val subset (8 eps x 2 conds).
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(Path(__file__).resolve().parent / "env"))
from gym_env import BackfillSchedulingEnv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "traces"
OUT = ROOT / "results" / "rl"
VAL_SUBSET = [f"v35_val_N{n}_{m}/ep{ep:03d}" for n in (6, 32) for m in ("derated", "faulty") for ep in (0, 1)]
COND_B = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3, telemetry_loss_pct=2,
              grant_delay_ticks=1, edge_buffer_capacity=2000, coupled_stall=True)  # mirror eval_p4prep.COND_B
PROFILE_W = {"balanced": (1.0, 1.0), "fresh_priority": (2.0, 0.5), "backfill_priority": (0.5, 2.0)}  # mirror gym_env.PROFILES


def make_env_fn(rank, mode, seed, profile="balanced", ablation=None):
    def _init():
        env = BackfillSchedulingEnv(use_sampler=True, mode=mode, macro_k=5, profile=profile,
                                    seed=seed + rank, imperfect_prob=0.80, ablation=ablation)
        return Monitor(env)
    return _init


class DuelCallback(BaseCallback):
    def __init__(self, run_dir, run_name, mode, deadline_s=2700, profile="balanced", ablation=None):
        super().__init__()
        self.run_dir = Path(run_dir); self.run_name = run_name; self.mode = mode; self.profile = profile; self.ablation = ablation
        self.best = -float("inf"); self._last_eval = 0; self._t0 = time.time(); self.deadline_s = deadline_s
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.curve = self.run_dir / "learning_curve.csv"
        with open(self.curve, "w", newline="") as f:
            csv.writer(f).writerow(["timestep", "val_score_sla3w", "best_reward", "elapsed_s"])
    def _eval_once(self):
        # Joint checkpoint score (Train-A2 Fix#1, Train-B profile-weighted): -(0.4*SLAprof_A +
        # 0.6*SLAprof_B) on the stratified 8-episode val subset x {Cond A, Cond B} (16 rollouts).
        # SLAprof uses this run's profile weights on fresh/back components (drop/undelivered 1.0x).
        sla_a, sla_b = [], []
        w_new, w_back = PROFILE_W[self.profile]
        for ep in VAL_SUBSET:
            for cond_kw, acc in (({}, sla_a), (COND_B, sla_b)):
                env = BackfillSchedulingEnv(episode_dir=str(TRACES / ep), mode=self.mode, macro_k=5, profile=self.profile, ablation=self.ablation, **cond_kw)
                obs, _ = env.reset(seed=0); done = False
                while not done:
                    act, _ = self.model.predict(obs, deterministic=True)
                    obs, r, term, trunc, _i = env.step(act); done = term or trunc
                m = env.sim.metrics()
                fresh_c = m["newDelayMean"] / 0.5 + m.get("newDelayP95", 0.0) / 2.0 + 25.0 * m.get("freshSloMissRate", 0.0)
                back_c = m["backDelayMean"] / 30.0 + m.get("backDelayP95", 0.0) / 60.0 + m.get("drainMean", 0.0) / 30.0
                acc.append(w_new * fresh_c + w_back * back_c + 150.0 * m.get("plr", 0.0) + 50.0 * (1.0 - m["delivBack"] / max(1, m["genBack"])))
        return -(0.4 * float(np.mean(sla_a)) + 0.6 * float(np.mean(sla_b)))
    def _on_step(self):
        el = time.time() - self._t0
        if self.num_timesteps % 25000 < 4:
            print(f"[duel] {self.run_name} t={self.num_timesteps} elapsed={el:.0f}s", flush=True)
        if el > self.deadline_s:
            raise TimeoutError(f"watchdog {self.deadline_s}s exceeded for {self.run_name}")
        if self.num_timesteps - self._last_eval >= 50000:
            self._last_eval = self.num_timesteps
            vr = self._eval_once()
            with open(self.curve, "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, vr, self.best, round(el, 1)])
            print(f"[val] {self.run_name} t={self.num_timesteps} val_reward={vr:.2f} best={self.best:.2f} elapsed={el:.0f}s", flush=True)
            if vr > self.best:
                self.best = vr; self.model.save(str(self.run_dir / "best_model"))
        return True


def train_one(run_name, mode, seed=101, total_steps=250000, n_envs=4, deadline_s=2700, profile="balanced", ablation=None):
    run_dir = OUT / run_name
    env_fns = [make_env_fn(r, mode, seed, profile, ablation) for r in range(n_envs)]
    venv = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)
    torch.set_num_threads(4)
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", batch_size=256, n_steps=1024, n_epochs=10,
                learning_rate=3e-4, gamma=0.995, gae_lambda=0.95, clip_range=0.2,
                ent_coef=0.01,  # Train-A3: param mode also gets entropy bonus (was 0.0 -> beta_occ collapse)
                policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh), verbose=0)
    # Train-A3: center param_edge Gaussian head at (0.5,0.5,0.5) with log_std=-0.5;
    # SB3 default (bias 0, ortho gain 0.01) starts every dim at the 0 boundary.
    try:
        if mode == "param_edge":
            model.policy.action_net.bias.data.fill_(0.5)
            model.policy.action_dist.log_std.data.fill_(-0.5)
            print("[init] param_edge action head centered bias=0.5 log_std=-0.5", flush=True)
    except Exception as _e:
        print(f"[init] WARN center action head failed: {_e}", flush=True)
    cb = DuelCallback(run_dir, run_name, mode, deadline_s=deadline_s, profile=profile, ablation=ablation)
    t0 = time.time(); aborted = False
    try:
        model.learn(total_timesteps=total_steps, callback=cb)
    except TimeoutError as e:
        aborted = True; print(f"[watchdog] {e}", flush=True)
    wall = time.time() - t0
    model.save(str(run_dir / "final_model"))
    meta = {"run_name": run_name, "mode": mode, "macro_k": 5, "profile": profile, "ablation": ablation, "seed": seed,
            "total_steps": total_steps, "device": "cpu", "n_envs": n_envs, "wall_s": wall,
            "gamma": 0.995, "best_val_reward_subset": cb.best, "aborted_watchdog": aborted,
            "imperfect_prob": 0.80}
    (run_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    (OUT / "learning_curves").mkdir(parents=True, exist_ok=True)
    import shutil; shutil.copy(run_dir / "learning_curve.csv", OUT / "learning_curves" / f"{run_name}.csv")
    print(f"[done] {run_name} wall={wall:.0f}s aborted={aborted} best_val={cb.best:.2f}", flush=True)
    venv.close(); del model
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["meta6", "param", "both"], required=True)
    ap.add_argument("--total-steps", type=int, default=250000)
    ap.add_argument("--n-envs", type=int, default=4)
    a = ap.parse_args()
    if a.run in ("meta6", "both"):
        train_one("duel_meta6_k5_s101", "discrete_meta", 101, a.total_steps, a.n_envs)
    if a.run in ("param", "both"):
        train_one("duel_paramedge_k5_s101", "param_edge", 101, a.total_steps, a.n_envs)