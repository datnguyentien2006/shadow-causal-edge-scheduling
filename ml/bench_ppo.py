"""30s micro-benchmark: SB3 PPO(MlpPolicy [64,64], batch=256, n_steps=1024) cuda vs cpu.

Uses a trivial constant-obs env so the measurement isolates policy rollout+update
throughput (env physics benchmarked separately via the twin). Prints steps/s,
wall time; peak RAM via tracemalloc is not meaningful for torch tensors, so VRAM
is read via torch.cuda.max_memory_allocated when on CUDA.
"""
import sys, time
import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

class Dummy(gym.Env):
    metadata = {}
    def __init__(self):
        self.observation_space = spaces.Box(-10, 10, shape=(650,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(650, dtype=np.float32), {}
    def step(self, a):
        return np.zeros(650, dtype=np.float32), 0.0, False, False, {}

def bench(device, seconds=30):
    env = Dummy()
    model = PPO("MlpPolicy", env, batch_size=256, n_steps=1024, device=device,
                policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh),
                verbose=0, seed=0)
    t0 = time.time()
    # train in chunks until budget consumed (learn() is not time-bounded precisely; chunk by total_timesteps)
    done_steps = 0
    while time.time() - t0 < seconds:
        model.learn(total_timesteps=4096, reset_num_timesteps=False)
        done_steps += 4096
    wall = time.time() - t0
    vram = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0.0
    print(f"device={device} steps={done_steps} wall={wall:.1f}s steps/s={done_steps/wall:.0f} "
          f"torch={torch.__version__} cuda_avail={torch.cuda.is_available()} vram_MB={vram:.0f}", flush=True)
    return done_steps / wall

if __name__ == "__main__":
    secs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    r_cpu = bench("cpu", secs)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        r_cuda = bench("cuda", secs)
        print(f"RESULT cpu={r_cpu:.0f} steps/s cuda={r_cuda:.0f} steps/s faster={'cuda' if r_cuda>r_cpu else 'cpu'}")
    else:
        print("RESULT cuda unavailable; cpu only", r_cpu)