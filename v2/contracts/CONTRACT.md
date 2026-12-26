# ShadowNet-V2 Locked Contract (`shadownet_v2.0`)

Frozen interface between Phase 2/3 (PyTorch, Kaggle) and Phase 4 (Pure-Java iFogSim2).
Every dimension, normalization, activation, clip bound and gate order below is LOCKED.
Cross-engine target: `< 1e-6` max abs diff on `h_t`, `delta_r_b`, `delta_n`, `delta_b`.

## 1. Observation contract

### Global vector `g_t` (D_g = 18), clipped to [-10, 10] after fixed deterministic scaling
No hidden running normalizer (running stats are kept ONLY in training-side PopArt, never in the exported forward).

| idx | name | definition (shadow-causal) |
|---|---|---|
| 0 | mean_occ | mean over active nodes of `occ_i = (sh_Qn_i + sh_Qb_i) / B_cap` (0 if `B_cap == 0`, unbounded) |
| 1 | max_occ | max of `occ_i` over active nodes (0 if `B_cap == 0`) |
| 2 | std_occ | population std of `occ_i` (0 if `B_cap == 0`) |
| 3 | mean_Qn_norm | mean `log1p(sh_Qn_i / C)`, `C = 1200` |
| 4 | mean_Qb_norm | mean `log1p(sh_Qb_i / C)` |
| 5 | std_Qn_norm | population std `log1p(sh_Qn_i / C)` |
| 6 | std_Qb_norm | population std `log1p(sh_Qb_i / C)` |
| 7 | fresh_growth | mean over active nodes `(sh_Qn_i - prev_sh_Qn_i)` |
| 8 | back_growth | mean `(sh_Qb_i - prev_sh_Qb_i)` |
| 9 | frac_silent | fraction of active nodes with `tick - last_recv_tick_i > 5` |
| 10 | log_B_cap_norm | `clip(log1p(B_cap) / log1p(8000), 0, 1)`; exactly `0.0` iff `B_cap == 0` (unbounded, no legacy floor) |
| 11 | log_N_norm | `log(active_n) / log(100)` |
| 12 | hat_delay_norm | EMA (alpha 0.05) of mean over received heartbeats `(recv_tick - sent_tick)` / 30 |
| 13 | hat_delay_jitter | EMA of `abs(mean_lag - prev_mean_lag)` / 30 |
| 14 | hat_loss_rate | EMA (alpha 0.05) of `missing/expected` over active nodes, where `missing` counts nodes with `tick - last_recv_tick > 10` (stale-heartbeat loss proxy; shadow-side receive counters only) |
| 15 | hat_sink_ratio | EMA of `(sink_deliv_cum - prev) / max(1, tokens_issued_delta)` (nominal ratio ~1) |
| 16 | silent_duration_max_norm | `max over active (tick - last_recv_tick) / 300` |
| 17 | mean_age_b_norm | mean over active `log1p(sh_head_b_age + elapsed_since_recv) / 4` |

### Per-node vector `x_{i,t}` = concat(local 10, z_ctx 12) = 22 dims, clipped [-10, 10]
Local 10 (masked by `node_mask[i]`, zero when inactive):

| idx | name | definition |
|---|---|---|
| 0 | hat_Qn_norm | `log1p(sh_Qn_i / C)` |
| 1 | hat_Qb_norm | `log1p(sh_Qb_i / C)` |
| 2 | hat_occ_i | finite (`B_cap > 0`): `clip(sh_Qb_i / B_cap, 0, 2)`; unbounded (`B_cap == 0`): `0.0` |
| 3 | d_hat_Qn_i | `sh_Qn_i - prev_sh_Qn_i` |
| 4 | d_hat_Qb_i | `sh_Qb_i - prev_sh_Qb_i` |
| 5 | hat_age_n_i | `log1p(sh_head_n_age + elapsed) / 4` |
| 6 | hat_age_b_i | `log1p(sh_head_b_age + elapsed) / 4` |
| 7 | tau_silent_i_norm | `(tick - last_recv_tick_i) / 300` |
| 8 | hat_arrival_rate_i | `(sh_gen_i delta since prev report) / max(1, elapsed_ticks)` |
| 9 | rel_occ_rank_proxy_i | `(occ_i - mean_occ) / (std_occ + 1e-4)` (O(N), zero-sort) |

`z_ctx` (12) = `tanh(W_ctx h_t + b_ctx)`, broadcast to every node.

V2.1 Pillar 1 (causal B_cap unmasking): the observer receives the TRUE `B_cap`
(`0` = unbounded, never disguised as 1200). `C_NOM = 1200.0` is a fixed
feature-scale constant for `log1p(q / C_NOM)`, not a capacity claim. Occupancy
features are undefined for unbounded buffers, so `g[0..2]`, `x[.,2]` and
`x[.,9]` are 0 there, while backfill magnitude remains visible in BOTH
conditions via `g[4]`, `g[6]`, `g[8]`, `x[.,1]`, `x[.,4]`, `x[.,6]`
(capacity-normalized `log1p(sh_Qb / C_NOM)` and deltas), letting an unbounded
(Cond A) policy actively suppress fresh service (`x[.,1]`/`g[4]` high ->
lower `r_b`).

## 2. Network

### Branch 1 - Tiny-GRU (input 18, hidden 32), PyTorch `nn.GRUCell` gate order (r, z, n)
```
r_t = sigmoid(W_ir g_t + b_ir + W_hr h_{t-1} + b_hr)
z_t = sigmoid(W_iz g_t + b_iz + W_hz h_{t-1} + b_hz)
n_t = tanh(W_in g_t + b_in + r_t * (W_hn h_{t-1} + b_hn))
h_t = (1 - z_t) * n_t + z_t * h_{t-1}          h_0 = zeros(32) at episode reset
```

Heads from `h_t` (V2.1 Pillar 2, Rule-Proactive-Queue residual base):
- `resid_rb = 0.45 * tanh(W_rb h_t + b_rb)`
- `qb_i = 1200 * expm1(clip(x_i[1], -10, 10)) * mask_i`; `qb = sum_i qb_i`;
  `bcap = expm1(clip(g[10], 0, 1) * log1p(8000))`;
  `ratio = qb / max(bcap, 1)` where `g[10] > 1e-6`, else `0`;
  `active = (ratio > 0.35) | (g[14] > 0.001)`;
  `rb_base = 0.15 + 0.20 * min(1.0, ratio)` where active, else `0.0`
- `rb_mean = clip(rb_base + resid_rb, 0.0, 0.45)`;
  `delta_r_b = rb_mean - 0.20` (executed-mean semantics);
  exported `rb` is the straight-through estimator
  `rb_base + resid_rb + (rb_mean - (rb_base + resid_rb)).detach()`
  (value `rb_mean`, gradient of `resid_rb`). Training samples
  `u_rb ~ N(resid_rb, sigma_rb)` and PPO log-prob is evaluated on `u_rb` vs
  `resid_rb`, NEVER on the clipped `rb_mean` (so gradients flow where
  `rb_base == 0`); the executed clipped action enters only the env/reward path.
- `z_ctx_t = tanh(W_ctx h_t + b_ctx)` (12 dims)

### Branch 2 - Shared NodeMLP (22 -> 24 -> 2, tanh hidden), applied independently per active node
```
hidden_i = tanh(W1 [x_local_i ; z_ctx_t] + b1)
raw_i    = W2 hidden_i + b2
(delta_n_i, delta_b_i) = 2.0 * tanh(raw_i)        in [-2, +2]
w_n_i = w_n_C2_base_i * exp(delta_n_i)
w_b_i = w_b_C2_base_i * exp(delta_b_i)
```
`w_n_C2_base_i`, `w_b_C2_base_i` are the C2 BACK/NEW weights computed with the canonical Fixed-C2 parameters (`r_b=0.20, beta_occ=0.00, beta_age=0.75`) and masked strictly by `node_mask[i]`; allocation then follows the exact O(N) work-conserving proportional grant procedure (quota, caps, post-cap remainder, snapshot-fill rollover, spillover).

### Identity property
With output heads zero-initialized (`head_rb`, `node_mlp` last layer weight+bias = 0), `resid_rb = 0`, so `rb = rb_base` exactly (the Rule-Proactive-Queue base above), `delta_n = delta_b = 0`, and `delta_r_b = rb_base - 0.20`. Legacy JSON without `base_policy` keeps the pre-V2.1 Fixed-C2 semantics `rb = clip(0.20 + delta_r_b, 0, 0.85)` with `delta_r_b = 0.65 * tanh(W_rb h_t + b_rb)`.

Training-only per-node critic (Pillar 3): `critic_node` MLP `Linear(32+22,64) -> Tanh -> Linear(64,32) -> Tanh -> Linear(32,1)` on `concat(h_c, xz.detach())`, masked per node. It is never exported (the exported actor stays 6023 params) and receives zero gradient leakage into the actor trunk by construction.

## 3. JSON schema
See `v2/contracts/shadownet_v2_schema.json`. Keys: `schema_version`, `dims`, `obs_clip`, `action_bounds` (`rb = [0.0, 0.45]`), `base_policy` (`rule_proactive_queue_v1` parameters; absent in legacy JSON), `base_c2`, `gru{W_ir,b_ir,W_hr,b_hr,W_iz,b_iz,W_hz,b_hz,W_in,b_in,W_hn,b_hn}`, `head_rb{W,b}`, `head_ctx{W,b}`, `node_mlp{W1,b1,W2,b2}`, `sha256_self` (weights-only), `metadata`.
Shapes: `W_ir (32,18)`, `b_ir (32)`, `W_hr (32,32)`, `b_hr (32)` (same for iz/hz/in/hn), `head_rb W (1,32) b (1)`, `head_ctx W (12,32) b (12)`, `node_mlp W1 (24,22) b1 (24)`, `W2 (2,24) b2 (2)`.
Torch Linear weights serialize `[out, in]`; forward is `x @ W.T + b`.

## 4. Causality contract
The observation builder receives ONLY shadow-side buffers: per-node last received heartbeat `(seqno, sent_tick, recv_tick)`, frozen report queues/heads/ages, believed-up flags, sink delivery counters, token counters, `B_cap`, `node_mask`. It NEVER receives live queues, live arrival rates, true outage booleans, true delay/loss configuration, or simulator internals. Ideal mode is the same function fed with fresh per-tick shadow updates.
