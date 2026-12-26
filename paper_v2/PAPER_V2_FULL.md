# Shadow-Causal Edge Scheduling V2: Safe Two-Timescale Residual Reinforcement Learning, Causal Identifiability Limits, and Sub-Microsecond Pure-Java Deployment

**Author:** datnguyentien2006, Independent Researcher, Ho Chi Minh City, Vietnam

**Artifact state:** branch `v2-adapter-ai`, commit `71f848495b888662249ee1f68dda9c9e132b46a2` (short `71f8484`), tag `v2-paper-lock-2026` (annotated tag object `fbb337dbdfe1fe0a7466ad029dcdcee86c0de9a4`). Manuscript: [`shadow_causal_edge_scheduling_v2.tex`](shadow_causal_edge_scheduling_v2.tex), [`references.bib`](references.bib), compiled [`shadow_causal_edge_scheduling_v2.pdf`](shadow_causal_edge_scheduling_v2.pdf). Frozen evidence bundle: [`../docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md`](../docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md) (SHA-256 `51c75982a96c50eddad5923aa34227671c6783148754b4fc47a5bf00a2a57d3b`).

## Abstract

Edge schedulers serving delay-sensitive fresh traffic and queued backfill traffic must allocate capacity under partial telemetry, link outages, and finite buffers. We present Shadow-Causal Edge Scheduling V2, a two-timescale residual reinforcement-learning system that layers a 6,023-parameter ShadowNet-V2 actor over a zero-parameter Rule-Proactive-Queue (RPQ) analytic controller. The actor couples a 32-unit gated recurrent unit with a permutation-invariant node MLP (24 hidden units), reads a strictly causal tensor of 18 global and 10 per-node features, and emits a residual reservation every 64 ticks plus per-node queue grants. Training uses grouped Monte-Carlo (GRPO-style) advantages, a censored-Gaussian (Tobit) reservation policy, and a physics-aligned safe trust region that removes a previously observed finite-buffer sign inversion. On a single one-shot 440-slot locked test over five held-out splits, the selected V2.2c-u40-cm64 policy attains SLA_v3 36.3388 versus RPQ 36.4398 (Δ = −0.1009, p = 2.70×10⁻⁸) and Fixed-C2 37.8201 (Δ = −1.4813, p = 1.20×10⁻¹²), including −0.2897 on crossnode and −0.1663 on large-N (N = 64, 100), with zero-shot extrapolation, no Condition-B collapse, and essentially preserved node-age fairness; we also report an honest loss on ghent_unseen (+2.9916 versus Fixed-C2). Validation closes 98.91% of the prior gap. The 164,059-byte JSON export (164 KB) is reproduced by a zero-dependency pure-Java port to 3.33×10⁻¹⁶ parity, at 0.011–0.110 ms per call for N = 6–100.

**Index Terms:** Edge computing, fog computing, reinforcement learning, scheduling, partial observability, group relative policy optimization, censored regression, trust region, Java, reproducibility.

---

## I. Introduction

Edge and fog computing platforms place computation and queueing resources near the network edge so that latency-critical workloads do not traverse the wide-area core [1], [2]. In such platforms, an edge scheduler routinely faces two semantically different traffic classes sharing links and buffers: *fresh* packets whose value decays quickly with queueing delay, and *backfill* or backlogged work that can tolerate delay but must eventually drain to preserve delivery guarantees [5], [6]. Congestion control and active queue management offer principled primitives for such sharing—random early detection [7], delay-based congestion avoidance [8], and explicit warnings against persistent buffers [9]—yet the operational problem here is harder: telemetry is partial and stale, links experience outages, buffers may be absent or finite, and the scheduler observes only delayed, lossy heartbeats rather than the true system state [19].

Learning a scheduler end-to-end in this setting is attractive because hand-tuned rules cannot adapt to distribution shift [25], but it is hazardous. Three failure modes recur. First, a learned controller can overfit the simulator's training physics: a finite-buffer condition that rarely appears in training may induce a sign flip in the learned reservation action at test time. Second, a policy that consumes privileged simulator parameters—load factors, arrival rates, outage schedules, random seeds—is not deployable and invalidates generalization claims [23]. Third, even a well-trained policy must eventually run inside the simulator or production stack; a Python-only prototype leaves the deployment contract untested. This paper reports a complete V2 study designed around these three hazards, including its negative results.

### Contributions

1. **Problem formulation and causal partial observability.** We formalize dual-queue edge scheduling with a five-pillar service-level agreement `SLA_v3 = fresh + back + plr_off + plr_on + undel`, separate node-age fairness metrics, and a strictly causal observation contract (18 global features, 10 per-node local features, a 12-dimensional context, a 32-unit GRU, and a shared 24-unit node MLP). The underlying V1 physics reference is reproduced to 7.105427357601002×10⁻¹⁵ over 18 episodes, with a model/JSON export parity of 1.5893×10⁻⁷ over 100 sequences and a zero-leakage allowlist of 67 training traces.
2. **Shadow-Causal V2 architecture and two-timescale training.** We combine a zero-parameter analytic Rule-Proactive-Queue (RPQ) base with a 6,023-parameter residual actor, trained by grouped Monte-Carlo advantages in the GRPO family [14] with a PPO-clipped surrogate [10], a Tobit censored-Gaussian policy [15] at the reservation boundary, and a physics-aligned safe trust region. The trust region removes the Condition-B sign inversion on all four training strata (rb = 0 minus RPQ > +2 points) and cures the validation collapse of the preceding physics-flipped pilot from +6.5041 to +0.0710 overall (98.91% gap closure).
3. **Governance and one-shot locked evaluation.** We document a pre-registered, single-pass protocol on 440 locked slots (220 episodes × two conditions) over five unseen splits with six frozen policies, episode-cluster bootstrap confidence intervals (B = 2000, seed 2026) [18], two-sided Wilcoxon tests [17], Holm–Bonferroni correction within five-split families [16], and pre-/post-unlock SHA-256 seals. We report the full mixed outcome: significant wins on crossnode and large-N, a tie on the nominal test split, a near-tie on IoT sensor traffic, and a significant loss to Fixed-C2 on ghent_unseen (+2.9916).
4. **Causal identifiability limits and pure-Java deployment.** We quantify what causal telemetry can and cannot identify: out-of-fold probes reach AUC 1.0 for condition identification (top feature `g10`) and 0.91–0.96 for reservation-direction labels, but the pre-specified causal oracle captures +2.0240 points on Condition A and a *negative* −0.7426 on Condition B, bounding finite-buffer headroom. We further provide a zero-dependency pure-Java inference engine and iFogSim2 adapter seam [1], [2] with 3.33×10⁻¹⁶ maximum cross-language parity and 0.011–0.110 ms per actor call for N = 6–100, leaving the frozen V1 Java simulator untouched.

**Roadmap.** Section II defines the system model and observation contract. Section III details RPQ, ShadowNet-V2, the training objective, and the safe trust region. Section IV specifies the locked-test protocol and sealing. Section V reports validation, site, locked-test, ablation, and safety results. Section VI covers the pure-Java deployment. Section VII discusses limitations and threats to validity, and Section VIII concludes with the reproducibility artifact.

---

## II. System Model and Causal Partial Observability

### A. Dual-Queue Edge Dynamics

We consider N edge nodes sharing a scheduling horizon of macro-ticks. Node i holds a fresh queue Qᶠᵢ(t) and a backfill queue Qᵇᵢ(t). Fresh workload carries hard latency value; backfill workload is schedulable only when it does not starve fresh traffic or starve individual nodes of service. The environment exposes two conditioning regimes. In **Condition A** the backfill buffer is effectively unbounded (b_cap = 0), so backfill may accumulate without overflow. In **Condition B** each node has a finite buffer b_cap > 0 (in our validation and training configurations, on the order of 10³ packets or fewer under training capacity derating), so persistent backfill queues cause drops, retransmissions, and stale grants.

At each macro-step, the scheduler sets a scalar reserve fraction r_b ∈ [0, 0.45], which determines the share of edge capacity held for fresh traffic, and per-node multiplicative deltas (δᶠᵢ, δᵇᵢ) ∈ [−2, 2]² applied to queue-service weights, normalized by a softmax and converted to integer grants. Capacity, arrivals, and outages evolve stochastically; links may be silent or lossy, and the scheduler receives only delayed heartbeat telemetry. All policies evaluated on locked test are restricted to causal telemetry defined below; simulator parameters such as load factor, arrival/drop rates, down-time means, seeds, and future outage schedules are forbidden as inputs.

### B. Service-Level Agreement and Fairness

The primary metric is the five-pillar additive loss

$$
\mathrm{SLA}_{v3} = \underbrace{\ell_{\mathrm{fresh}} + \ell_{\mathrm{back}}}_{\text{queueing delay}} + \underbrace{\ell_{\mathrm{plr,off}} + \ell_{\mathrm{plr,on}}}_{\text{loss penalties}} + \underbrace{\ell_{\mathrm{undel}}}_{\text{undelivered}},
$$

where lower is better. Offline and online loss pillars are tracked separately (plr_total = plr_off + plr_on). Separately, node fairness is measured by worst-node age at the final tick (worst_age_max over slots / worst_final mean), the slot-mean of final mean node age (mean_age), and the per-tick mean age. Fairness is deliberately not folded into SLA_v3: a policy that reduces mean loss by starving a subset of nodes would be visible here. On locked test, the pillar-sum identity SLA_v3 = fresh + back + plr_off + plr_on + undel holds over all 2,640 policy-slot records with maximum absolute error 5.6843×10⁻¹⁴ (tolerance 10⁻⁵).

### C. Causal Observation Tensor

At macro-tick t the policy observes a state (g_t, x_t, M_t): a global vector g_t ∈ ℝ¹⁸, a per-node matrix x_t ∈ ℝ^{N×10} with an alive mask M_t ∈ {0,1}^N. The observation-contract table below summarizes the features. All entries are built from delayed queue snapshots, queue growth, stale-report fractions, EMA heartbeat delay/jitter/loss, sink-delivery ratio, silence duration, and node ages. In particular, `g10 = clip(log(1+b_cap)/log(8000), 0, 1)` is the only feature that distinguishes finite from unbounded buffers, and `g14 = hat_loss_rate` is an EMA of stale-heartbeat loss; both arise from telemetry available at decision time. Snapshot differences use only past reports.

| Idx | Feature | Meaning (causal telemetry only) |
|---|---|---|
| g0 | mean_occ | Mean buffer occupancy (q_n+q_b)/b_cap; 0 if unbounded |
| g1, g2 | max_occ, std_occ | Maximum and dispersion of occupancy |
| g3, g4 | mean_qn, mean_qb | log(1+Q̄ᶠ/1200), log(1+Q̄ᵇ/1200) |
| g5, g6 | std_qn, std_qb | Dispersion of normalized queues |
| g7, g8 | growth_n, growth_b | Snapshot ΔQᶠ, ΔQᵇ per macro |
| g9 | frac_silent | Share of edges whose last report is > 5 ticks old |
| g10 | log_B_cap | clip(log(1+b_cap)/log(8000), 0, 1); 0 under Cond. A |
| g11 | log_N | log(1+N) normalized node count |
| g12, g13 | hat_delay, jitter | EMA staleness and its jitter (0 under Cond. A) |
| g14 | hat_loss_rate | EMA stale-heartbeat loss; RPQ activity trigger |
| g15 | hat_sink_ratio | EMA delivery / (tick·120) coarse ratio |
| g16 | silent_dur_max | Normalized maximum silence duration |
| g17 | mean_age_b | Normalized mean backfill-node age |
| x0, x1 | hat_Qn, hat_Qb | Normalized shadow fresh/backfill queue lengths |
| x2 | hat_occ | clip(hat_Qb/b_cap, 0, 2); 0 unbounded |
| x3, x4 | d_hat_Qn, d_hat_Qb | Queue changes since previous report |
| x5, x6 | hat_age_n, hat_age_b | Shadow fresh/backfill node ages |
| x7 | tau_silent | Normalized silence duration |
| x8 | hat_arrival_rate | Fresh queue / max(1, tick) (non-CONTRACT; unchanged) |
| x9 | rel_occ_rank | Relative occupancy rank proxy |

**Physics fidelity and leakage discipline.** The unified V1/V2 kernel reproduces the frozen V1 physics reference with maximum absolute deviation 7.105427357601002×10⁻¹⁵ over 18 episodes (Gate 2, target < 10⁻⁶). The Python-to-JSON actor parity on 100 sequences is 1.5893328164651166×10⁻⁷ (Gate 5). The zero-test-leakage gate (Gate 7) restricts training to 67 allowlisted traces under `traces/v1_v2_train_nominal/` and raises a negative assertion on any held-out path; no leaked path or forbidden string is present. The 11-file V1 freeze guard matches 11/11 SHA-256 hashes throughout the study. One known non-CONTRACT detail is disclosed: node feature x8 is implemented as a queue/tick ratio rather than a true arrival-rate delta; it was left untouched (`x8_fix=false`) to preserve bit-identical baselines. Feature-importance probes do not place x8 in the top-5 of the best condition (`V1_single_tick` logistic), regime, or need-higher probes, but x8 enters the top-5 in some variants (rank 3 for the best `y_need_lower_rb` probe `max__x_max_8`, and the `V3_final` `y_cond` MLP variant `last__x_max_8`); this remains a disclosed observation-contract limitation.

---

## III. Methodology: Shadow-Causal V2 Architecture

### A. Rule-Proactive-Queue Analytic Base

RPQ is a zero-parameter controller computed from the causal tensor. Let x_{n,1} be the clipped normalized backfill queue of node n, g10 the buffer-capacity indicator, and g14 the stale-heartbeat loss EMA. With clip_10(u) = min(10, max(−10, u)):

$$
\begin{aligned}
q_b &= \sum_{n=1}^{N} 1200\,\mathrm{expm1}(\mathrm{clip}_{10}(x_{n,1}))\,M_n,\\
b_{\mathrm{cap}}^{*} &= \mathrm{expm1}(\mathrm{clip}(g_{10},0,1)\log(1+8000)),\\
\rho &= \mathbf{1}[g_{10}>10^{-6}]\,\frac{q_b}{\max(b_{\mathrm{cap}}^{*},1)},\\
\mathrm{active} &= \mathbf{1}[\rho>0.35]\;\lor\;\mathbf{1}[g_{14}>0.001],\\
r_b^{\mathrm{base}} &= \mathrm{active}\cdot(0.15+0.20\min(1,\rho)).
\end{aligned}
$$

The constants are exactly those exported in the checkpoint `base_policy` record: ratio threshold 0.35, loss threshold g14 = 0.001, lower reserve r_b_lo = 0.15, slope 0.20 (so the base lies in {0} ∪ [0.15, 0.35]), and execution bound [0, 0.45]. Under Condition A, g10 = 0 and (in validation) g14 = 0, hence r_b_base = 0 and RPQ always selects zero reservation. Under Condition B, RPQ reserves 0.15–0.35 whenever the backfill queue exceeds 35% of the estimated buffer or telemetry loss exceeds 10⁻³.

### B. ShadowNet-V2 Actor

The policy factorizes into a temporal context path and a permutation-invariant node path:

$$
\begin{aligned}
h_t &= \mathrm{GRU}_\theta(g_t, h_{t-1}),\qquad h_t\in\mathbb{R}^{32},\\
o_t &= W_h h_t + b_h \in \mathbb{R}^{13},\qquad z_t = \tanh(o_{t,0:12}),\\
\mu_{r,t} &= \mathrm{resid\_scale}\cdot\tanh(o_{t,12}),\\
u_{t,i} &= \tanh(W_1 x_{t,i} + W_z z_t + b_1)\in\mathbb{R}^{24},\\
(\delta^Q_{t,i},\delta^B_{t,i}) &= 2\tanh(W_2 u_{t,i}+b_2)\,M_{t,i}.
\end{aligned}
$$

The GRU [13] has 32 hidden units and is reset at episode boundaries; h_0 = 0. Recurrent policies of this kind are a standard response to partial observability [20], [21], [24]. The node MLP shares weights across all N nodes (permutation invariance in the spirit of Deep Sets [22]) and uses only local features plus the global context z_t, so the actor is defined for any N and transfers zero-shot across node counts (validated on N = 6, 32, 64, 100 and N = 24 probes). The actor exports to JSON with 6,023 parameters: GRU 4,992; reservation head 33 (32×1+1); context head 396 (32×12+12); node MLP 602 (24×22+24+2×24+2). Including critic heads, the full PyTorch state dictionary has 21,644 parameters; only the actor is exported for deployment. The JSON export is 164,059 bytes (164 KB; SHA-256 `55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a`). At step zero with output heads zero-initialized, μ_r = 0 and δ = 0, so the executed reservation equals the clipped RPQ base exactly; the Java step-0 check measures action difference 0.0.

### C. Two-Timescale Coherent-MC GRPO with a Tobit Reservation Policy

Decisions need not occur at every macro-tick. We use a two-timescale cadence (M_rb, M_node): the reservation residual is refreshed when t mod M_rb = 0 and node deltas when t mod M_node = 0, holding the previous offsets between refresh ticks. The locked-test main policy uses (64, 64); every-step uses (1, 1); the earlier V2.1.4b site-breakthrough probes used (131, 64).

Because the reward is terminal SLA_v3 and episodes are long, we train with grouped Monte-Carlo returns (a GRPO-style relative-advantage estimator [14]). Each training update samples K_ep episodes per environment over E = 8 environments and G = 4 group members; the PPO importance ratio is clipped [10], [11], [12]. With group membership k and group return/advantage statistics,

$$
A_i = w_k\,\mathrm{clip}\!\left(\frac{G_i-\mathrm{mean}_k}{\sqrt{\mathrm{var}_k+\sigma_{\mathrm{floor}}^2}}, -c, c\right),\qquad
w_k=\min\!\left(1,\frac{\mathrm{std}_k}{\delta_{\mathrm{dead}}}\right),
$$

with σ_floor = 0.08, deadband δ_dead = 0.08, and c = 3.0. Since γ = λ = 1.0 and the reward is terminal −SLA_v3, the coherent Monte-Carlo return equals the episode return for every alive tick; the deadband down-weights near-flat groups and the floor prevents tiny-variance amplification.

The reservation action is stochastic during training. We draw a latent Z_t ~ Normal(m_t, σ_t²) with m_t = r_b_base + μ_{r,t} and execute the censored action

$$
r_b^{\mathrm{exec}}_t = \mathrm{clip}(Z_t, \ell_t, u_t),
$$

with Tobit (censored-Gaussian) log-probability [15]

$$
\log p(z)=
\begin{cases}
\log\Phi\!\left(\frac{\ell-m}{\sigma}\right), & z\le\ell,\\
-\tfrac12\!\left(\frac{z-m}{\sigma}\right)^2-\log(\sigma\sqrt{2\pi}), & \ell<z<u,\\
\log\!\left(1-\Phi\!\left(\frac{u-m}{\sigma}\right)\right), & z\ge u,
\end{cases}
$$

where ℓ_t, u_t are the trust-region bounds below. Computing the log-probability on the latent Z_t rather than on the clipped action avoids the zero-gradient pathology at 0 and 0.45. Entropy is evaluated by the corresponding exact censored expression; the entropy coefficient decays linearly from 0.0015 to 0.0005 and the learning rate from 10⁻³ to 3×10⁻⁵ (cosine) over 48 updates; we use 4 epoch passes over 64 minibatch chunks of 32-step sequences. To prevent state-blind collapse of the reservation bias, training adds an L2 penalty (0.01) on the head bias and clamps it to ±0.05 after each optimizer step; these act only in the optimizer, never in the log-probability mapping or in rollout sampling.

**PPO identity checks.** Rollout and update paths share exactly the same stored bounds and latent log-probabilities. In the dedicated identity receipt, the maximum log-probability discrepancy between rollout and re-evaluation is 0.0 for the reservation head and 1.1920928955078125×10⁻⁷ for the node head (factored reconstruction 2.05×10⁻⁷); the zero-step KL is 0.0 (reservation) and 4.67×10⁻¹⁷ (node); zero-step clip fraction is 0.0; maximum value discrepancy is 8.94×10⁻⁸. For the trust-region configuration with M_rb = M_node = 64, per-environment bounds match the formula to 0.0, the executed reservation always lies within bounds, and the b_cap = 0 environments use the full [0, 0.45] range. The legacy trust-region-off path remains backward compatible.

### D. Physics Alignment and the Safe Trust-Region Residual

The preceding V2.2b pilot was "physics-flipped": it trained on a mismatched finite-buffer capacity distribution (mean b_cap near 340 on large-N training strata versus 2,000 in validation, with 3.44× buffer overfill instead of 1.73× and realized load 1.14 versus 0.87), learned a predominantly negative reservation residual, and collapsed on Condition B at validation (+12.8769 at update 60; +2.3793 at update 30). Diagnostic probes localized the sign flip to the N = 32 Condition-B strata and showed that the causal observations already identify the condition and reservation direction. The V2.2c remedy is twofold: (i) restore the training capacity distribution toward validation-like load and capacity statistics, and (ii) constrain the executed reservation to a physics-aligned safe set.

The executed action obeys the state-dependent trust region

$$
\ell_t=
\begin{cases}
0, & b_{\mathrm{cap}}=0,\\
0.65\,r_b^{\mathrm{base}}_t, & b_{\mathrm{cap}}>0,
\end{cases}
\qquad
u_t=
\begin{cases}
0.45, & b_{\mathrm{cap}}=0,\\
\min(0.45,\; r_b^{\mathrm{base}}_t+0.10), & b_{\mathrm{cap}}>0.
\end{cases}
$$

**Proposition 1 (no Condition-B reservation collapse).** Under Condition B, if RPQ is active (r_b_base ∈ [0.15, 0.35]), every executed reservation satisfies r_b_exec ∈ [0.65 r_b_base, min(0.45, r_b_base + 0.10)], hence r_b_exec ≥ 0.65 · 0.15 = 0.0975 > 0. The learned policy can reduce but cannot annihilate the rule's reservation; it can also add at most +0.10 above the rule. Under Condition A, the bound reverts to [0, 0.45].

*Proof.* Immediate from the censored action and the trust-region definition: the lower bound is monotone in r_b_base and clipping cannot produce a negative value when r_b_base ≥ 0.15. ∎

The training-pool manifest gate confirms the restored finite-buffer physics. All four Train-B strata satisfy SLA_v3(r_b = 0) − SLA_v3(RPQ) > +2 points: +2.9074 (N = 6 derated), +7.2616 (N = 6 faulty), +5.5155 (N = 32 derated), and +2.6129 (N = 32 faulty). Realized correlation ρ (arrival-to-capacity load) lies in [0.8098, 0.8462] across all eight strata (gate range [0.70, 0.97]). Large-N finite-buffer capacity is genuinely varied: b_cap has mean 2,086.4 (std 626.8, min 1,164, max 3,066) for N = 32 derated B and mean 2,222.0 (std 585.5, min 1,151, max 3,107) for N = 32 faulty B. The training pool consists of 192 episodes (eight strata × 24), 6,550 ticks each, with real-trace fraction 1.0 in overall, Condition A, and Condition B; all 67 distinct trace paths lie under the nominal training allowlist, with zero validation or locked-split references. Two honest limitations remain: the faulty/derated capacity bands are narrow and design-anchored to validation ranges rather than sensitivity-swept, and under Train-A derated strata the static reserve r_b = 0.20 still has positive headroom over RPQ (+11.6183 at N = 6; +1.5214 at N = 32), so Train-A is not by itself a generalization test.

![Figure 1. Shadow-Causal V2 architecture and two-timescale control. RPQ base + ShadowNet-V2 actor (6,023 parameters) + cadence (64, 64) + safe trust region; training with grouped MC GRPO and Tobit censored-Gaussian policy.](figures/fig1_architecture_two_timescale.svg)

---

## IV. Experimental Governance and One-Shot Locked Test Protocol

### A. Data Partitions, Validation, and Probe Design

All training uses 67 allowlisted nominal traces and no held-out data. Development uses two fixed panels. The first is **Full-Val**: 160 slots (80 Condition A, 80 Condition B) from the `v35_val_*` suites, stratified into eight cells (N ∈ {6, 32} × {derated, faulty} × {A, B}, 20 slots each), evaluated at 6,550 ticks with the same kernel as locked test. The second is the **Fixed Module D** synthetic probe: a deterministic four-phase workload with phase length 600 macros, 2,400 probe ticks, 120 phase macros, total capacity 120, backfill fraction 0.5, third-phase burst parameter 15, and seeds 506 (N = 6) and 524 (N = 24). RPQ scores 58.1310 (N = 6), 63.9487 (N = 24), mean 61.0398. Policies are scored in cadence-matched (64, 64) and every-step (1, 1) modes; positive delta means worse than RPQ. The 160-slot selection panel and Module D are disjoint from locked test.

**Causal identifiability probe.** We ask what any causal policy could achieve on Full-Val using only the observation contract. A five-fold, episode-grouped out-of-fold protocol builds 160 slots grouped into 80 episode clusters (two condition slots per episode), so no episode contributes to both training and test folds. Labels include condition y_cond, regime y_regime, whether the static-oracle reservation should be higher or lower than RPQ (y_need_higher, n1 = 42; y_need_lower, n1 = 16), and continuous oracle-minus-RPQ difference (mean 0.5262, std 1.6635). Four observation views are probed (single-tick 48-dim; early-summary 144-dim; running-decision 144-dim; final-episode 144-dim) with logistic, ridge, and 32-unit MLP probes, yielding 48 probe results across 24 variants. The pre-specified causal oracle uses a multi-class logistic classifier on the final-episode view to choose among the eight static reservation grid points {0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45}; best-of-24 is reported only as an optimistic bound.

### B. Locked Splits and the One-Shot Protocol

The locked test is a single pass with no tuning, no re-runs, and no additional unlocks after the pre-unlock manifest. Five primary unseen splits are evaluated; each primary episode yields two slots (Condition A and Condition B):

- `test`: 40 episodes × 2 = 80 slots (N = 6; 20 derated + 20 faulty episodes, ep000–ep019 each).
- `crossnode`: 40 episodes × 2 = 80 slots (N = 6; 20 derated + 20 faulty; derated episodes split across two track processes ep000–ep009 and ep010–ep019).
- `ghent_unseen`: 40 episodes × 2 = 80 slots (N = 6; 20 derated + 20 faulty).
- `iot_sensor_test`: 20 episodes × 2 = 40 slots (N = 6; 60× time-scale suite only, single IoT regime, empty outage file).
- `test_N32`: 80 episodes × 2 = 160 slots, a documented *family alias* for large-N suites: N = 64 (80 slots) plus N = 100 (80 slots), 20 episodes per suite × four suites. No literal N = 32 locked-test directory exists; N = 32 appears only in validation.

Totals are 220 episodes, 440 slots, 11 suites, 280 N = 6 slots, 80 N = 64 slots, and 80 N = 100 slots. Every episode contributes both conditions (220/220 dual-condition groups; zero singletons). Legacy `v1_v2_test*` and `crossnode_test*` suites plus `iot_sensor_test_1x/10x` (120 episodes, 240 slots, 400 files) are locked but excluded from the primary five splits and were not evaluated. The primary scope therefore deliberately excludes low-information auxiliary suites, which limits claims of universality.

Six frozen policies are evaluated on every slot (2,640 policy-slot records): Fixed-C2 (V1 constant r_b = 0.20, β_occ = 0.00, β_age = 0.75, applied every macro); RPQ (analytic base, every macro); V2.2c-u40-cm64 (full actor, (64, 64), trust region on); V2.2c-u40-m1 (full actor, every step (1, 1)); V2.2c-u40-rb_only (node head disabled, (64, 64)); and V2.2c-u40-node_only (reservation residual disabled, (64, 64)). The selected checkpoint is update 40 ("best" equals "best_trained" byte-identically); update 48 is the final checkpoint. The evaluator was frozen at SHA-256 `1f0d4a2f57964c0fdd9fdcb03aa51477c4231caaaad1d403e4d54a615f2a46f7` (90,907 bytes). It uses the pure-NumPy JSON backend `json_numpy`: the PyTorch `.pt` file was not loaded and torch was not imported during the locked test. Parity of this backend was verified in a pre-unlock dry run and embedded in the receipts: forward max absolute difference 7.0112×10⁻⁸ (tolerance 10⁻⁶), rollout SLA difference 0.0, all-fields difference 4.5972×10⁻⁹, and V2.2c-vs-receipt difference 1.6465×10⁻⁹ (PyTorch) and 6.2516×10⁻⁹ (NumPy). These parity values are embedded dry-run evidence, not freshly re-executed inside the locked run.

**Two parallel tracks and one shot.** Locked evaluation ran as two detached processes (Track A: Condition-A slots and part of crossnode; Track B: Condition-B slots and the remainder) launched 3.56 ms apart. Track A completed in 1,000.362 s with 220 slots/110 episodes; Track B completed in 965.847 s with 220 slots/110 episodes; overall wall time equals 1,000.362 s. Both logs end with status COMPLETE and zero-byte stderr; receipts contain zero NaN fields. Process exit codes were not captured by the detached launcher (disclosed); completion evidence is the terminal log status, empty stderr, and strict-parse receipts. Peak RSS reached 617.914 MB (Track A) and 616.195 MB (Track B), above the 600 MB soft target; this is disclosed as a resource finding, not a correctness gate.

### C. Pre-/Post-Unlock Immutability Seal

Before unlocking, a manifest of 63,187 bytes (SHA-256 `efdb5b3bcc1c97f6733e09c07658f40ad8ceee475122bc996c49b47262a6c975`) pinned 19 files and recorded the V1 freeze guard (11 entries) and the pre-unlock repository diff. The pre-unlock state was branch `v2-adapter-ai` at base commit `cbf426ac`; after the audit, the sealed evidence and pure-Java bridge were committed as `71f848495b888662249ee1f68dda9c9e132b46a2` and tagged `v2-paper-lock-2026` (tag object `fbb337dbdfe1fe0a7466ad029dcdcee86c0de9a4`). Sealing evidence: (i) raw `git diff` is 914,053 bytes with SHA-256 `ae7a1482b3d4add42d2097a3f7ac5db95aaa7954db6912cee6d0d77dbb76a4e2`, identical before and after unlocking; (ii) the V1 freeze guard matches 11/11 model hashes with zero drift; (iii) all 19 pinned files show zero post-unlock drift; (iv) the selected checkpoint hashes are `b799af3749d994c3664c27a6786f8c3939be211ea98d0474001a6eb680e472ed` (100,866 bytes, `.pt`) and `55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a` (164,059 bytes, JSON, embedded self-hash `9103db2695c3e6d75bd262f9123f8648e7d687befd2cabc83623b2689668a567`); and (v) the unified environment `v1_unified_njit.py` is pinned at SHA-256 `1a64014f34286dc4654947dad41c1e34a5689253ecdf82465280e9cbc1fc3ee3` (108,713 bytes). Receipt immutability is verified after the one-shot run. No post-unlock training, tuning, or additional locked evaluation occurred.

### D. Statistical Protocol

Each comparison uses paired per-slot differences d_s = SLA_policy(s) − SLA_ref(s) on the same slots, so negative means favor the policy. Confidence intervals are paired episode-level percentile bootstrap intervals with B = 2,000 resamples and fixed seed 2026 [18]; resampling is over trace clusters (trace_id = suite/episode) with replacement, preserving all condition slots of a sampled trace within the scope. Raw two-sided p-values are paired Wilcoxon signed-rank tests with `zero_method='wilcox'` [17]. Multiplicity is controlled by Holm–Bonferroni [16] within each family of m = 5 split-level tests for a given policy pair and scope type (pooled, Condition A, Condition B), yielding 21 families (7 pairs × 3 scope types) over the five splits; the overall 440-slot pooled p-values are reported raw (p_Holm not applicable). For the overall pooled estimate we report

$$
p^{\mathrm{adj}}_{(i)} = \min\!\Big(1,\; \max_{j\le i}(m-j+1)\,p_{(j)}\Big)
$$

for ordered raw p-values p_(1) ≤ … ≤ p_(m). Win/tie/loss (W/T/L) counts compare paired slots at tie tolerance 10⁻⁶; ties arise both from exact equivalence (e.g., Condition A with r_b = 0) and near-identical losses.

---

## V. Empirical Results

**Overview.** Table I reports the primary locked-test generalization, Table II the pillar/fairness and knockout results, Table III the Phase-2 validation arc, Table IV the two-timescale site proofs of life, and Table V the inference and deployment contract. Figures 2–5 complement the tables.

### A. Phase-2 Validation Arc and Causal Identifiability Limits

Table III reports the Phase-2 validation arc on Full-Val 160 and the fixed Module D probe; Figure 2 shows the corresponding generalization trajectory and identifiability summary. The misaligned V2.2 policy (update 20) was +1.4165 behind RPQ overall, and the physics-flipped V2.2b pilot degraded further: +1.2007 at update 30 (with Condition B +2.3793, N = 32 +1.6358) and +6.5041 at update 60 (Condition B +12.8769, N = 32 +11.3572). The V2.2c Safe-Residual policy at update 40 reaches 44.4652 overall, just +0.0710 behind RPQ, with Condition A +0.0015, Condition B +0.1405, N = 6 +0.2492, and N = 32 −0.1073. Relative to the V2.2b-update-60 gap of 6.504145, this closes (6.504145 − 0.070967)/6.504145 = 98.9089% of the gap; relative to update 30 it closes 94.0898%. The final update-48 policy is similar (44.4698, +0.0755; N = 32 −0.0779). Under every-step cadence the V2.2c policies are worse than under (64, 64): update 40 scores 44.9775 (+0.5833) and update 48 scores 44.6675 (+0.2732). The untrained zero-init fallback scores 44.3945 (+0.00027), indistinguishable from RPQ.

The fixed Module D probe tempers the validation story: V2.2c-u40 is +0.3294 worse than RPQ on the mean of N = 6 and N = 24, with N = 24 +0.5226 (only N = 6 +0.1363 is within +0.25). The failure decomposes into phase-shift redistribution on N = 6 (phase 3 +0.7947, phase 4 −0.6603) and all-positive phase deltas on N = 24. The static sweep oracle (per-slot best fixed reservation among eight grid points) scores 42.7290 (−1.6653 versus RPQ), showing a real headroom of 1.6653 points. This headroom is not symmetric across conditions.

**Identifiability asymmetry.** Condition identification from causal telemetry is easy: the out-of-fold probe reaches AUC 1.0, with g10 (the buffer-cap indicator) as the top feature. Regime (derated versus faulty) identification is moderate (AUC 0.7498–0.8503; best 0.8503, A = 0.8337, B = 0.8625). Reservation-direction labels are highly predictable: need-higher AUC ranges 0.9517–0.9626 (best 0.9626; A = 0.9371, B = 0.9776), and need-lower ranges 0.9062–0.9627 (best 0.9627; B = 0.9160; no Condition-A positives exist, n1 = 0 in A and 16 in B). Continuous difference regression reaches AUC 0.8693 and direction accuracy 0.8358. Identifiability alone, however, does not imply realizable gain. The pre-specified causality-constrained oracle selects SLA_OOF = 43.7536 overall, capturing +0.6407 points (38.47% of the 1.6653 static headroom), but this decomposes into +2.0240 on Condition A (81.18% of the 2.4932 A-headroom; SLA = 38.6872 versus RPQ 40.7112) and a *negative* −0.7426 on Condition B (−88.68% of the 0.8375 B-headroom; SLA = 48.8200 versus RPQ 48.0774). Changing the reservation on 51/160 slots helps overall primarily through Condition A. The best-of-24 variant reaches +0.8845 overall, +2.1941 on A, and still −0.4251 on B; it is optimistic by construction and not the primary. We therefore treat the causal-oracle Condition B ceiling as negative: within this action space and observation contract, static-grid reservation selection on Condition B is not reliably beneficial, which bounds what any causal policy can claim there. Static-oracle decomposition on Condition B still suggests 0.8375 points of theoretical headroom (possibly dynamic and unproven), so the negative OOF capture reflects estimation/realization difficulty rather than absence of headroom.

#### Table III — Phase-2 Validation Generalization Arc and Fixed Module D Probe

Cells are SLA_v3 mean with delta versus RPQ in parentheses (negative better). Full-Val = 160 slots (80 Condition A + 80 Condition B), `v35_val_*` only; N6_80 / N32_80 are means of the four n = 20 strata. Fixed-C2 = static sweep r_b = 0.20; RPQ = V2.1 rule-proactive-queue; V2.2 = misaligned u20 final; V2.2b = physics-flipped u30 (best trained) / u60 (final), cadence M_rb = 131 / M_node = 64; V2.2c = Safe-Residual + physics-aligned u40 (best) / u48 (final), cadence 64/64; Static Oracle = per-slot best static grid; OOF Causal Oracle = pre-specified V3_final logistic classifier on causal telemetry. Module D cells are policy minus RPQ (positive worse) on mean(N6, N24) and on N24; RPQ Module D = 58.1310 (N6), 63.9487 (N24), mean 61.0398 (0/0 reference).

| Policy / step (Full-Val 160) | Overall160 | CondA80 | CondB80 | N6_80 | N32_80 | Mod-D mean Δ | Mod-D N24 Δ |
|---|---|---|---|---|---|---|---|
| Fixed-C2 (static sweep rb=0.20) | 48.1242 (+3.7299) | 47.5282 (+6.8170) | 48.7202 (+0.6428) | 47.7668 (+3.7097) | 48.4816 (+3.7501) | n/a | n/a |
| RPQ (V2.1 rule-proactive-queue) | 44.3943 (+0.0000) | 40.7112 (+0.0000) | 48.0774 (+0.0000) | 44.0570 (+0.0000) | 44.7315 (+0.0000) | 0 / 0 | 0 / 0 |
| V2.2 misaligned (u20 final) | 45.8108 (+1.4165) | 42.3335 (+1.6223) | 49.2881 (+1.2107) | 45.5697 (+1.5126) | 46.0519 (+1.3204) | −0.9486 | −0.0558 |
| V2.2b physics-flipped (u30 best trained) | 45.5950 (+1.2007) | 40.7333 (+0.0222) | 50.4567 (+2.3793) | 44.8228 (+0.7657) | 46.3673 (+1.6358) | +0.4005 | +0.5039 |
| V2.2b physics-flipped (u60 final) | 50.8984 (+6.5041) | 40.8425 (+0.1314) | 60.9543 (+12.8769) | 45.7081 (+1.6510) | 56.0887 (+11.3572) | +0.7196 | +1.0163 |
| V2.2b u00 fallback (zero-init, not trained) | 44.3945 (+0.0003) | 40.7112 (+0.0000) | 48.0779 (+0.0005) | 44.0574 (+0.0004) | 44.7317 (+0.0002) | n/a | n/a |
| V2.2c Safe-Residual (best u40, M64/64) | 44.4652 (+0.0710) | 40.7126 (+0.0015) | 48.2179 (+0.1405) | 44.3063 (+0.2492) | 44.6242 (−0.1073) | +0.3294 | +0.5226 |
| V2.2c Safe-Residual (final u48, M64/64) | 44.4698 (+0.0755) | 40.7480 (+0.0369) | 48.1916 (+0.1142) | 44.2860 (+0.2290) | 44.6536 (−0.0779) | +0.3011 | +0.4609 |
| OOF Causal Oracle (primary pre-specified) | 43.7536 (−0.6407) | 38.6872 (−2.0240) | 48.8200 (+0.7426) | n/a | n/a | n/a | n/a |
| Static Oracle (per-slot best static grid) | 42.7290 (−1.6653) | 38.2180 (−2.4932) | 47.2399 (−0.8375) | 41.5632 (−2.4939) | 43.8947 (−0.8368) | n/a | n/a |

Note on the OOF Causal Oracle row: captured gains relative to RPQ are +0.6407 overall (38.47%), +2.0240 on Condition A (81.18%), and −0.7426 on Condition B (−88.68%); the table's parenthetical signs follow the "delta vs RPQ" convention where negative is better only for SLA values, so the B row's selected SLA 48.8200 is worse than RPQ 48.0774 (+0.7426 higher loss). Best-of-24 probe: overall gain +0.88447 (optimistic), CondA +2.19409, CondB −0.42514; 6/24 variants positive overall; 51/160 slots changed r_b.

![Figure 2. Validation generalization arc and causal identifiability limits.](figures/fig2_generalization_arc_and_identifiability.svg)

### B. Two-Timescale Site Breakthrough (V2.1.4b)

Before the full 160-slot validation, single-slot proof-of-life probes demonstrated that two-timescale reinforcement learning can break static behavior on selected sites. Table IV reports the V2.1.4b rows: 12-update Track A/B runs at seed 101 with cadence (131, 64), evaluated against per-slot RPQ and the best eight-point static reservation grid. On Ep1 (Condition A, N = 6 derated), final cadence reaches SLA_v3 = 16.7920, beating both RPQ (25.0755, Δ = −8.2835) and the best static grid (17.0138 at rb 0.45, by 0.2218). On Ep4 (Condition B, N = 32 faulty), final cadence reaches 167.5846 versus RPQ 180.0041 (−12.4195 points) and beats the best static grid (173.4994 at rb 0.0) by 5.9148 points, while reducing worst-node age from 130.8909 to 71.2854 (−45.54%) and mean node age from 23.7639 to 4.3859 (−81.54%). Ep3 also improves (−1.8231). The pure node-only variant on Ep4 achieves −1.7645 points (178.2396) with exactly zero worst-age loss and −4.64% mean age. Negative results are equally clear: Ep2 (faulty Condition A) regresses by +0.7493 (and node-only by +0.3867; the best static grid equals RPQ at rb 0), and Ep1/Ep3 worst-age values sit slightly above RPQ (+4.80% / +0.43%). Each row is one slot at a single seed with 12 updates; these are existence proofs and ablations of mechanism, not population estimates.

#### Table IV — Site-Specific Two-Timescale Breakthrough (V2.1.4b)

12-update Track A/B runs, seed 101, cadence M_rb = 131 / M_node = 64. Rows are single-slot probes: Ep1–Ep4 joint (full two-timescale learning); Ep2_nodeonly / Ep4_nodeonly freeze the reservation head. RPQ SLA and RPQ node ages are per-slot values; best static grid = minimum over the 8-point rb grid (rb0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.45). Pillars = fresh/back/plr_off/plr_on/plr_total/undel of final cadence-matched policy.

| Row (cond; suite/ep) | RPQ SLA | Best static (rb) | Final cadence | Δ vs RPQ | Final every-step | Δ every | Worst age final (RPQ; Δ, %) | Mean age final (RPQ; Δ, %) | Pillars final f/b/off/on/tot/und | mean_rb | P(rb=0) | median KL rb/node |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ep1 (A; v35_val_N6_derated/ep000) | 25.0755 | 17.0138 (rb0.45) | 16.7920 | −8.2835 | 20.0740 | −5.0015 | 8.4816 (8.0933; +0.3882 / +4.80%) | 1.4914 (1.4267; +0.0647 / +4.54%) | 0.8973/1.1293/0.0000/0.0000/0.0000/14.7654 | 0.0632 | 0.1000 | 0.0100/0.0064 |
| Ep2 (A; v35_val_N6_faulty/ep001) | 188.7926 | 188.7926 (rb0.0) | 189.5419 | +0.7493 | 189.3033 | +0.5107 | 84.0429 (82.6297; +1.4132 / +1.71%) | 68.6691 (68.5899; +0.0792 / +0.12%) | 139.5419/0.0000/0.0000/0.0000/0.0000/50.0000 | 0.0000 | 1.0000 | 0.0050/0.0044 |
| Ep2_nodeonly (A; v35_val_N6_faulty/ep001) | 188.7926 | 188.7926 (rb0.0) | 189.1794 | +0.3867 | 189.2267 | +0.4341 | 84.1706 (82.6297; +1.5409 / +1.86%) | 68.6193 (68.5899; +0.0295 / +0.04%) | 139.1794/0.0000/0.0000/0.0000/0.0000/50.0000 | 0.0000 | 1.0000 | 0.0000/0.0051 |
| Ep3 (B; v35_val_N6_derated/ep000) | 31.7449 | 29.9498 (rb0.45) | 29.9217 | −1.8231 | 30.1410 | −1.6039 | 8.3051 (8.2698; +0.0353 / +0.43%) | 1.7142 (1.7083; +0.0059 / +0.34%) | 2.0506/1.1898/2.7173/0.1370/2.8543/23.8270 | 0.3350 | 0.0000 | 0.0082/0.0056 |
| Ep4 (B; v35_val_N32_faulty/ep001) | 180.0041 | 173.4994 (rb0.0) | 167.5846 | −12.4195 | 173.1486 | −6.8555 | 71.2854 (130.8909; −59.6056 / −45.54%) | 4.3859 (23.7639; −19.3780 / −81.54%) | 76.6766/11.4798/13.9735/18.1669/32.1405/47.2878 | 0.0264 | 0.7168 | 0.0182/0.0026 |
| Ep4_nodeonly (B; v35_val_N32_faulty/ep001) | 180.0041 | 173.4994 (rb0.0) | 178.2396 | −1.7645 | 178.2429 | −1.7612 | 130.8909 (130.8909; +0.0000 / +0.00%) | 22.6611 (23.7639; −1.1027 / −4.64%) | 110.8807/1.4891/12.7937/21.2266/34.0203/31.8495 | 0.1806 | 0.0038 | 0.0000/0.0028 |

Ep4 final vs best static = −5.9148 points; Ep1 final vs best static = −0.2218; Ep4_nodeonly final vs best static = +4.7402 (worse). Ep4 pure node-only criterion met via Ep4; Ep2 pure node-only is a negative result (final 189.1794 vs static/RPQ 188.7926, +0.3867). Core math checks: min KL_node any update 6.15×10⁻⁴; median KL_node by run 0.00265–0.00640; Ep2 rb_only equals RPQ exactly (0.0).

### C. One-Shot Locked Test Generalization

Table I reports the primary locked-test results; Figure 3 visualizes the forest of policy differences. On the pooled 440 slots, V2.2c-u40-cm64 attains SLA_v3 = 36.3388 (std 46.0990), compared with Fixed-C2 37.8201 (std 46.0992), RPQ 36.4398 (std 46.2406), V2.2c-u40-m1 36.5236, rb_only 36.4210, and node_only 36.3392. Relative to Fixed-C2 the full policy improves by −1.4813 (95% CI [−2.6185, −0.4483], p = 1.20×10⁻¹², W/T/L 270/37/133). Relative to RPQ it improves by −0.1009 (95% CI [−0.1511, −0.0511], p = 2.70×10⁻⁸, W/T/L 241/53/146). The margin over RPQ is real but small (0.10 point on a mean loss near 36), and the split picture is mixed. RPQ itself beats Fixed-C2 by −1.3804 (p = 2.62×10⁻⁷, W/T/L 241/56/143).

Per split, for cm64 versus RPQ (negative better): `crossnode` −0.2897 (95% CI [−0.4001, −0.1750], p = 7.64×10⁻⁶, p_Holm = 3.06×10⁻⁵, 55/0/25) and `test_N32` −0.1663 ([−0.2578, −0.0639], p = 1.62×10⁻⁷, p_Holm = 8.08×10⁻⁷, 116/0/44) are significant wins; `test` is +0.1170 worse ([0.0072, 0.2349], p = 0.375, p_Holm = 1.0, 36/8/36, not significant); `iot_sensor_test` is +0.000005 (p = 0.735, p_Holm = 1.0, 3/34/3, a practical tie); and `ghent_unseen` is −0.0499 versus RPQ (p = 0.966, p_Holm = 1.0, 31/11/38). Versus Fixed-C2, cm64 significantly improves on `test` (−0.9025, p = 0.000293, Holm 0.00117, 56/2/22), `crossnode` (−4.7590, p = 0.000888, Holm 0.00266, 56/0/24), and `test_N32` (−2.7385, p = 1.18×10⁻¹², Holm 5.9×10⁻¹², 128/0/32); it is statistically tied on IoT (+0.000005, p = 0.735, Holm 0.735) and loses significantly on `ghent_unseen` by +2.9916 ([1.3099, 4.9946], p = 0.00142, p_Holm = 0.00285, 27/1/52). The Condition-stratified table shows that the overall win is present in both conditions but larger in Condition B: the 220-slot weighted means are Condition A cm64 32.3579 versus RPQ 32.4320 (−0.0741) and Fixed-C2 34.9287 (−2.5709); Condition B cm64 40.3198 versus RPQ 40.4476 (−0.1278) and Fixed-C2 40.7115 (−0.3917).

**Cadence holds the gain.** Every-step execution (m1) is not better than the two-timescale (64, 64) cadence. Overall m1 scores 36.5236: it improves on Fixed-C2 (−1.2966, p = 7.88×10⁻⁵) but is +0.0838 worse than RPQ (p = 0.344, not significant; CI on RPQ−m1 [−0.1636, −0.0090]) and +0.184741 worse than cm64 (4-dp +0.1847). The gap is largest on `test_N32`, where m1 is +0.3020 worse than cm64 (42.8787 versus 42.5766, and +0.1358 worse than RPQ), and on `crossnode` (+0.1249 worse than cm64). By split, m1 vs RPQ: test +0.2811 (p = 0.248), crossnode −0.1647 (p = 0.000226, Holm 0.00113), ghent +0.0730 (p = 0.283), iot −0.000005 (p = 0.401), test_N32 +0.1358 (p = 0.939). Thus the 64-tick decision cadence is part of the locked-test gain, not an implementation detail.

#### Table I — One-Shot Locked Test Generalization (440 slots, five unseen splits, six frozen policies)

Conventions: Δ = policy − reference (negative = policy better). CI = paired episode-level percentile bootstrap over trace clusters (trace_id = suite/ep; B = 2000, seed = 2026, resampling clusters with replacement preserving all condition slots of a sampled trace in scope); p_raw = two-sided paired Wilcoxon signed-rank (zero_method='wilcox'); p_Holm = Holm–Bonferroni adjusted p within the m = 5 split family of the same pair and scope type (pooled / CondA / CondB); n/a = overall 440 is not in the 5-split family; W/T/L(policy) = slots where policy better / tie / worse at tie tolerance 1e-6.

**(a) Pooled SLA_v3 means (lower is better)**

| Scope (n slots) | Fixed-C2 | RPQ | V2.2c-u40-cm64 | V2.2c-u40-m1 | V2.2c-u40-rb_only | V2.2c-u40-node_only |
|---|---|---|---|---|---|---|
| test/pooled (80) | 30.1103 ± 36.3105 | 29.0908 ± 35.7799 | 29.2078 ± 35.8499 | 29.3719 ± 36.3956 | 29.1862 | 29.1037 |
| crossnode/pooled (80) | 64.9376 ± 63.1916 | 60.4682 ± 65.6839 | 60.1786 ± 65.5183 | 60.3035 ± 65.5766 | 60.2777 | 60.3685 |
| ghent_unseen/pooled (80) | 22.1745 ± 35.6222 | 25.2160 ± 40.0074 | 25.1661 ± 39.8316 | 25.2890 ± 39.9774 | 25.1969 | 25.1840 |
| iot_sensor_test/pooled (40) | 0.3157 ± 0.1883 | 0.3157 ± 0.1883 | 0.3157 ± 0.1883 | 0.3157 ± 0.1883 | 0.3157 | 0.3157 |
| test_N32/pooled (160) | 45.3152 ± 40.3263 | 42.7429 ± 39.2148 | 42.5766 ± 39.0708 | 42.8787 ± 39.2758 | 42.7483 | 42.5258 |
| overall_pooled_440 (440) | 37.8201 ± 46.0992 | 36.4398 ± 46.2406 | 36.3388 ± 46.0990 | 36.5236 ± 46.2944 | 36.4210 | 36.3392 |

**(b) Comparisons for V2.2c-u40-cm64 and V2.2c-u40-m1 vs Fixed-C2 and RPQ**

| Scope | Policy | vs Fixed-C2: Δ [95% CI]; p_raw/p_Holm; W/T/L | vs RPQ: Δ [95% CI]; p_raw/p_Holm; W/T/L |
|---|---|---|---|
| test | cm64 | −0.9025 [−2.5345, 0.6110]; 0.000293/0.00117; 56/2/22 | +0.1170 [0.0072, 0.2349]; 0.375/1; 36/8/36 |
| crossnode | cm64 | −4.7590 [−9.4173, −0.5621]; 0.000888/0.00266; 56/0/24 | −0.2897 [−0.4001, −0.1750]; 7.64e-06/3.06e-05; 55/0/25 |
| ghent_unseen | cm64 | +2.9916 [1.3099, 4.9946]; 0.00142/0.00285; 27/1/52 | −0.0499 [−0.1034, −0.0054]; 0.966/1; 31/11/38 |
| iot_sensor_test | cm64 | +0.0000 [−2.95e-07, 1.39e-05]; 0.735/0.735; 3/34/3 | +0.0000 [−2.95e-07, 1.39e-05]; 0.735/1; 3/34/3 |
| test_N32 | cm64 | −2.7385 [−3.9424, −1.6167]; 1.18e-12/5.9e-12; 128/0/32 | −0.1663 [−0.2578, −0.0639]; 1.62e-07/8.08e-07; 116/0/44 |
| overall_440 | cm64 | −1.4813 [−2.6185, −0.4483]; 1.2e-12/n/a; 270/37/133 | −0.1009 [−0.1511, −0.0511]; 2.7e-08/n/a; 241/53/146 |
| test | m1 | −0.7384 [−2.2867, 0.7568]; 0.0156/0.0469; 48/2/30 | +0.2811 [0.0527, 0.5745]; 0.248/0.991; 35/5/40 |
| crossnode | m1 | −4.6341 [−9.2831, −0.4371]; 0.0527/0.105; 45/0/35 | −0.1647 [−0.2753, −0.0481]; 0.000226/0.00113; 53/0/27 |
| ghent_unseen | m1 | +3.1145 [1.3366, 5.1694]; 4.03e-05/0.000161; 20/1/59 | +0.0730 [−0.0632, 0.2900]; 0.283/0.991; 29/11/40 |
| iot_sensor_test | m1 | −0.0000 [−4.13e-06, 1.91e-07]; 0.401/0.401; 4/33/3 | −0.0000 [−4.13e-06, 1.91e-07]; 0.401/0.991; 4/33/3 |
| test_N32 | m1 | −2.4365 [−3.6213, −1.3296]; 2.25e-07/1.12e-06; 105/0/55 | +0.1358 [0.0326, 0.2515]; 0.939/0.991; 86/0/74 |
| overall_440 | m1 | −1.2966 [−2.4426, −0.2328]; 7.88e-05/n/a; 222/36/182 | +0.0838 [0.0090, 0.1636]; 0.344/n/a; 207/49/184 |

Additional comparison records (from receipt): RPQ vs Fixed-C2 overall: +1.3804 [0.3456, 2.5177]; p_raw 2.62e-07; W/T/L(policy RPQ) 241/56/143 (Fixed-C2 W/T/L 143/56/241). RPQ vs Fixed-C2 on test: −1.0196 [−2.5826, 0.4262]; p = 0.00109/0.00436; 52/8/20. RPQ vs Fixed-C2 on crossnode: −4.4694 [−9.1042, −0.2637]; p = 0.229/0.457; 42/0/38. RPQ vs Fixed-C2 on ghent: +3.0415 [1.3126, 5.0778]; p = 0.0119/0.0358; 27/8/45. RPQ vs Fixed-C2 on iot: 0.0 [0, 0]; p = 1/1; 0/40/0. RPQ vs Fixed-C2 on test_N32: −2.5723 [−3.7833, −1.4643]; p = 4.36e-10/2.18e-09; 120/0/40.

**(c) Condition-stratified (Condition A / Condition B)**

| Scope (n) | Fixed-C2 | RPQ | cm64 | m1 | cm64−Fixed: Δ; p_raw/p_Holm | cm64−RPQ: Δ; p_raw/p_Holm |
|---|---|---|---|---|---|---|
| test/CondA (40) | 29.2062 ± 45.0114 | 27.5698 ± 44.2429 | 27.5713 ± 44.2559 | 27.7523 ± 45.0783 | −1.6349; 0.0636/0.191 | +0.0015; 0.677/1 |
| test/CondB (40) | 31.0145 ± 24.6829 | 30.6117 ± 24.4610 | 30.8443 ± 24.6268 | 30.9915 ± 24.7383 | −0.1701; 0.000197/0.00059 | +0.2326; 0.211/0.634 |
| crossnode/CondA (40) | 76.2189 ± 85.2119 | 67.1070 ± 89.8440 | 66.9229 ± 89.5814 | 66.9864 ± 89.6542 | −9.2960; 0.0655/0.191 | −0.1841; 0.0155/0.0777 |
| crossnode/CondB (40) | 53.6563 ± 21.6964 | 53.8294 ± 21.6486 | 53.4342 ± 21.6676 | 53.6206 ± 21.7574 | −0.2221; 4.13e-05/0.000165 | −0.3952; 0.000102/0.000512 |
| ghent/CondA (40) | 25.2949 ± 43.9401 | 31.4132 ± 50.3696 | 31.2945 ± 50.0909 | 31.5151 ± 50.2908 | +5.9996; 5.21e-05/0.00026 | −0.1187; 0.412/1 |
| ghent/CondB (40) | 19.0542 ± 24.2421 | 19.0189 ± 24.2339 | 19.0377 ± 24.2673 | 19.0630 ± 24.2834 | −0.0165; 0.619/1 | +0.0188; 0.39/0.779 |
| iot/CondA (20) | 0.1786 ± 0.0633 | 0.1786 ± 0.0633 | 0.1786 ± 0.0633 | 0.1786 ± 0.0633 | −0.0000; 1/1 | −0.0000; 1/1 |
| iot/CondB (20) | 0.4529 ± 0.1711 | 0.4529 ± 0.1711 | 0.4529 ± 0.1711 | 0.4529 ± 0.1711 | +0.0000; 0.735/1 | +0.0000; 0.735/0.779 |
| test_N32/CondA (80) | 30.6493 ± 48.4086 | 26.0982 ± 45.1754 | 26.0451 ± 45.0552 | 26.0921 ± 45.1434 | −4.6042; 0.000721/0.00288 | −0.0531; 0.0216/0.0864 |
| test_N32/CondB (80) | 59.9810 ± 21.8828 | 59.3875 ± 21.9249 | 59.1081 ± 21.8290 | 59.6652 ± 21.9926 | −0.8729; 7.84e-15/3.92e-14 | −0.2795; 0.00016/0.000641 |
| overall CondA (220, derived) | 34.928715 | 32.431957 | 32.357864 | n/a | −2.57085; n/a | −0.074092; n/a |
| overall CondB (220, derived) | 40.711528 | 40.447551 | 40.319787 | n/a | −0.391740; n/a | −0.127764; n/a |

Conditional W/T/L(policy) records for cm64: test/CondA vs Fixed 26/2/12, vs RPQ 19/8/13; test/CondB vs Fixed 30/0/10, vs RPQ 17/0/23; crossnode/CondA vs Fixed 26/0/14, vs RPQ 25/0/15; crossnode/CondB vs Fixed 30/0/10, vs RPQ 30/0/10; ghent/CondA vs Fixed 6/1/33, vs RPQ 15/11/14; ghent/CondB vs Fixed 21/0/19, vs RPQ 16/0/24; iot/CondA all 0/20/0; iot/CondB vs Fixed/RPQ 3/14/3; test_N32/CondA vs Fixed 48/0/32, vs RPQ 54/0/26; test_N32/CondB vs Fixed 80/0/0, vs RPQ 62/0/18. m1 conditional means are listed above; derived 220-slot overall m1 values were not reported.

![Figure 3. Locked-test forest plot.](figures/fig3_locked_test_forest_plot.svg)

### D. Knockout Attribution and Two-Head Synergy

Table II (part b) lists all 16 scopes for the knockout arms; Figure 4 visualizes component removal and Condition-B safety. Overall 440, removing either head does not improve on the full actor: rb_only scores 36.4210 (+0.0821 worse than full; 95% CI [0.0583, 0.1058], p = 3.07×10⁻⁷, 151/53/236 arm W/T/L); node_only scores 36.3392 (+0.0004, p = 0.00537, 252/440 ties, practically indistinguishable). Attribution is strongly split-dependent. On `test_N32`, the node head carries the gain: disabling it (rb_only) costs +0.1717 ([0.1349, 0.2094], p = 5.08×10⁻¹², Holm 2.54×10⁻¹¹), while disabling the reservation head (node_only) slightly helps (−0.0508, p = 0.372). On `crossnode`, both heads contribute additively: removal costs +0.0991 (rb_only, p = 0.0736) and +0.1899 (node_only, p = 2.58×10⁻⁵, Holm 1.29×10⁻⁴); in Condition B their costs are +0.0141 and +0.3799, and in Condition A +0.1841 and 0.0. On `test`, removing either head slightly helps (−0.0216 / −0.1041, not significant); on `ghent_unseen`, removing either slightly hurts (+0.0308 / +0.0179); on IoT both are null. This reverses the validation-160 picture, where both single-head ablations beat the full actor (rb_only −0.0584, node_only −0.0326 for best u40). The honest reading is that no single head explains the gain uniformly and the learned residual pair is mildly harmful on the nominal test split.

#### Table II — Physical Pillars, Node-Age Fairness, and Knockout Attribution

**(a) Pillar means, node-age fairness, and reservation statistics (Fixed-C2 / RPQ / V2.2c-u40-cm64)**

| Scope | Policy | SLA | fresh | back | plr_off | plr_on | undel | plr_tot | worst_max | worst_fin | mean_age | mean_rb | P(rb=0) | mean mu_rb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall_pooled_440 | Fixed-C2 | 37.8201 | 26.6753 | 1.1650 | 1.5799 | 2.4287 | 5.9712 | 4.0086 | 338.9951 | 13.5435 | 3.8547 | 0.2000 | 0.0000 | +0.0000 |
| overall_pooled_440 | RPQ | 36.4398 | 21.1588 | 2.1669 | 1.5193 | 2.4313 | 9.1634 | 3.9506 | 312.6034 | 9.8823 | 2.7931 | 0.0614 | 0.6614 | +0.0000 |
| overall_pooled_440 | cm64 | 36.3388 | 20.8398 | 2.2440 | 1.5692 | 2.3410 | 9.3448 | 3.9102 | 313.5098 | 9.7514 | 2.7760 | 0.0455 | 0.6612 | −0.2891 |
| test/pooled | Fixed-C2 | 30.1103 | 19.5363 | 1.4801 | 1.4319 | 1.0091 | 6.6529 | 2.4410 | 165.3586 | 8.6684 | 4.2332 | 0.2000 | 0.0000 | +0.0000 |
| test/pooled | RPQ | 29.0908 | 14.5917 | 2.7493 | 1.3030 | 1.0185 | 9.4283 | 2.3214 | 93.3219 | 5.4428 | 2.5976 | 0.0655 | 0.6591 | +0.0000 |
| test/pooled | cm64 | 29.2078 | 14.1162 | 2.8300 | 1.4148 | 0.9894 | 9.8574 | 2.4042 | 92.5719 | 5.4781 | 2.6149 | 0.0494 | 0.6591 | −0.3021 |
| crossnode/pooled | Fixed-C2 | 64.9376 | 46.7412 | 1.2687 | 3.2446 | 4.6543 | 9.0289 | 7.8989 | 338.9951 | 24.7918 | 10.8162 | 0.2000 | 0.0000 | +0.0000 |
| crossnode/pooled | RPQ | 60.4682 | 35.8372 | 2.3906 | 3.1488 | 4.6963 | 14.3954 | 7.8451 | 312.6034 | 18.4070 | 7.5518 | 0.0851 | 0.5519 | +0.0000 |
| crossnode/pooled | cm64 | 60.1786 | 35.3001 | 2.4508 | 3.2296 | 4.6294 | 14.5687 | 7.8589 | 313.5098 | 18.0268 | 7.4485 | 0.0629 | 0.5513 | −0.3217 |
| ghent_unseen/pooled | Fixed-C2 | 22.1745 | 17.4377 | 1.0368 | 0.0726 | 1.0016 | 2.6258 | 1.0742 | 149.1600 | 5.5538 | 3.3837 | 0.2000 | 0.0000 | +0.0000 |
| ghent_unseen/pooled | RPQ | 25.2160 | 16.3437 | 1.9319 | 0.0720 | 1.0001 | 5.8684 | 1.0721 | 127.6475 | 5.0708 | 3.0828 | 0.0218 | 0.8588 | +0.0000 |
| ghent_unseen/pooled | cm64 | 25.1661 | 16.2591 | 1.9611 | 0.0725 | 0.9991 | 5.8744 | 1.0715 | 127.4642 | 5.0234 | 3.0867 | 0.0161 | 0.8581 | −0.2618 |
| iot_sensor_test/pooled | Fixed-C2 | 0.3157 | 0.3157 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3917 | 0.1376 | 0.1323 | 0.2000 | 0.0000 | +0.0000 |
| iot_sensor_test/pooled | RPQ | 0.3157 | 0.3157 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3917 | 0.1376 | 0.1323 | 0.0000 | 1.0000 | +0.0000 |
| iot_sensor_test/pooled | cm64 | 0.3157 | 0.3157 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3917 | 0.1376 | 0.1323 | 0.0000 | 1.0000 | −0.1712 |
| test_N32/pooled | Fixed-C2 | 45.3152 | 31.4205 | 1.3110 | 1.9701 | 3.3465 | 7.2670 | 5.3166 | 250.2534 | 17.7031 | 1.3508 | 0.2000 | 0.0000 | +0.0000 |
| test_N32/pooled | RPQ | 42.7429 | 24.7216 | 2.4231 | 1.9162 | 3.3287 | 10.3533 | 5.2449 | 180.5972 | 12.6815 | 1.0318 | 0.0825 | 0.5341 | +0.0000 |
| test_N32/pooled | cm64 | 42.5766 | 24.3928 | 2.5501 | 1.9568 | 3.1288 | 10.5481 | 5.0857 | 181.2776 | 12.5177 | 1.0259 | 0.0610 | 0.5341 | −0.3093 |

Pillars sum to SLA_v3 (max abs error 5.6843×10⁻¹⁴ over 2,640 records, tolerance 1e-5; `fresh+back+plr_off+plr_on+undel`; plr_total = plr_off+plr_on is informational and not part of the sum). worst_max = max over slots of worst-node final age; worst_fin = mean over slots of worst-node final age; mean_age = mean over slots of mean-node final age; lower better.

**(b) Knockout attribution: arm − full (positive = arm worse = component contributes improvement); CI/p/W/T/L(arm)**

| Scope | full cm64 | rb_only | node_only | rb_only − full [95% CI]; p_raw/p_Holm; W/T/L(arm) | node_only − full [95% CI]; p_raw/p_Holm; W/T/L(arm) |
|---|---|---|---|---|---|
| test/pooled | 29.2078 | 29.1862 | 29.1037 | −0.0216 [−0.0473, 0.0026]; 0.268/0.804; 38/8/34 | −0.1041 [−0.2183, 0.0037]; 0.254/1; 16/48/16 |
| test/CondA | 27.5713 | 27.5698 | 27.5713 | −0.0015 [−0.0372, 0.0339]; 0.677/1; 13/8/19 | −0.0000 [0, 0]; 1/1; 0/40/0 |
| test/CondB | 30.8443 | 30.8027 | 30.6361 | −0.0417 [−0.0902, 0.0038]; 0.206/0.826; 25/0/15 | −0.2083 [−0.4366, 0.0074]; 0.254/1; 16/8/16 |
| crossnode/pooled | 60.1786 | 60.2777 | 60.3685 | +0.0991 [0.0205, 0.1784]; 0.0736/0.294; 35/0/45 | +0.1899 [0.1041, 0.2804]; 2.58e-05/0.000129; 8/40/32 |
| crossnode/CondA | 66.9229 | 67.1070 | 66.9229 | +0.1841 [0.0388, 0.3446]; 0.0155/0.0777; 15/0/25 | −0.0000 [0, 0]; 1/1; 0/40/0 |
| crossnode/CondB | 53.4342 | 53.4483 | 53.8141 | +0.0141 [−0.0470, 0.0753]; 0.819/1; 20/0/20 | +0.3799 [0.2083, 0.5608]; 2.58e-05/0.000129; 8/0/32 |
| ghent_unseen/pooled | 25.1661 | 25.1969 | 25.1840 | +0.0308 [−0.0147, 0.0854]; 0.893/1; 37/11/32 | +0.0179 [0.0014, 0.0386]; 0.499/1; 16/44/20 |
| ghent_unseen/CondA | 31.2945 | 31.4132 | 31.2945 | +0.1187 [0.0333, 0.2318]; 0.412/1; 14/11/15 | −0.0000 [0, 0]; 1/1; 0/40/0 |
| ghent_unseen/CondB | 19.0377 | 18.9806 | 19.0735 | −0.0570 [−0.1148, −0.0057]; 0.242/0.826; 23/0/17 | +0.0359 [0.0028, 0.0771]; 0.499/1; 16/4/20 |
| iot_sensor_test/pooled | 0.3157 | 0.3157 | 0.3157 | −0.0000 [−1.39e-05, 2.95e-07]; 0.735/1; 3/34/3 | −0.0000 [0, 0]; 1/1; 0/40/0 |
| iot_sensor_test/CondA | 0.1786 | 0.1786 | 0.1786 | −0.0000 [0, 0]; 1/1; 0/20/0 | −0.0000 [0, 0]; 1/1; 0/20/0 |
| iot_sensor_test/CondB | 0.4529 | 0.4529 | 0.4529 | −0.0000 [−2.77e-05, 5.89e-07]; 0.735/1; 3/14/3 | −0.0000 [0, 0]; 1/1; 0/20/0 |
| test_N32/pooled | 42.5766 | 42.7483 | 42.5258 | +0.1717 [0.1349, 0.2094]; 5.08e-12/2.54e-11; 38/0/122 | −0.0508 [−0.1358, 0.0243]; 0.372/1; 30/80/50 |
| test_N32/CondA | 26.0451 | 26.0982 | 26.0451 | +0.0531 [0.0163, 0.0988]; 0.0216/0.0864; 26/0/54 | −0.0000 [0, 0]; 1/1; 0/80/0 |
| test_N32/CondB | 59.1081 | 59.3984 | 59.0064 | +0.2903 [0.2234, 0.3585]; 2.29e-10/1.14e-09; 12/0/68 | −0.1017 [−0.2716, 0.0485]; 0.372/1; 30/0/50 |
| overall_pooled_440 | 36.3388 | 36.4210 | 36.3392 | +0.0821 [0.0583, 0.1058]; 3.07e-07/n/a; 151/53/236 | +0.0004 [−0.0406, 0.0410]; 0.00537/n/a; 70/252/118 |

**Condition-B safety.** No Cond-B blow-up: CondB (220 slots) cm64 40.3198 (exact 40.319787) vs Fixed-C2 40.7115 (40.711528; −0.391740) and RPQ 40.4476 (40.447551; −0.127764). Per split CondB cm64 vs Fixed-C2 / vs RPQ: test 30.8443 (−0.1701 / +0.2326, exact +0.232631); crossnode 53.4342 (−0.2221 / −0.3952); ghent_unseen 19.0377 (−0.0165 / +0.0188); iot_sensor_test 0.452928 (+0.000009 / +0.000009); test_N32 59.1081 (−0.8729 / −0.2795). Worst locked CondB regression vs RPQ = +0.2326 (test); vs Fixed-C2 = +0.000009 (iot). Contrast Val V2.2b collapse: CondB +2.3793 u30 / +12.8769 u60; Overall +1.2007 / +6.5041. Mechanism: in CondB the negative rb residual is clipped inside [0.65*rb_base, min(0.45, rb_base+0.10)] (CondA b_cap=0 → rb=0), so executed rb stays at or above the RPQ rule instead of collapsing to 0. Honest qualification: CondB margin vs RPQ is small and split-dependent (+0.2326 loss on test); on CondA gains are larger overall (32.3579 vs 32.4320, −0.0741).

**Node-age fairness.** Overall 440: worst_age_max 313.51 vs RPQ 312.60 (+0.29%), worst_final 9.7514 vs 9.8823 (−1.32%), mean_age 2.7760 vs 2.7931 (−0.61%); Fixed-C2 339.00 / 13.543 / 3.855. Overall CondA (220): worst_final 10.9315 vs RPQ 10.9768 (−0.41%), mean_age 3.7302 vs 3.7100 (+0.54%). Overall CondB (220): worst_max 47.578 vs 45.479 (+4.62%), worst_final 8.5712 vs 8.7877 (−2.46%), mean_age 1.8218 vs 1.8761 (−2.89%). Per split pooled worst_final cm64 vs RPQ: test 5.4781 vs 5.4428 (+0.64% worse, the only split where mean worst-final is worse); crossnode 18.0268 vs 18.4070 (−2.07%); ghent_unseen 5.0234 vs 5.0708 (−0.93%); iot 0.1376 vs 0.1376 (equal); test_N32 12.5177 vs 12.6815 (−1.29%). worst_age_max cm64 vs RPQ: test 92.57 vs 93.32 (−0.80%); crossnode 313.51 vs 312.60 (+0.29%); ghent 127.46 vs 127.65 (−0.14%); iot 0.3917 vs 0.3917 (equal); test_N32 181.28 vs 180.60 (+0.38%). Mean age cm64 vs RPQ per split pooled: test 2.6149 vs 2.5976 (+0.67% worse); crossnode 7.4485 vs 7.5518 (−1.37%); ghent 3.0867 vs 3.0828 (+0.13%); iot 0.1323 vs 0.1323; test_N32 1.0259 vs 1.0318 (−0.57%). Honest negative: on ghent_unseen, Fixed-C2 has lower SLA (22.1745 vs 25.1661) but worse node age (worst_final 5.5538 / mean age 3.3837 vs V2.2c 5.0234 / 3.0867): Fixed-C2 wins the primary SLA metric at the cost of worse node age, while V2.2c dominates Fixed-C2 on fairness.

### E. The ghent_unseen Loss

On `ghent_unseen`, the simpler Fixed-C2 baseline attains SLA_v3 = 22.1745 versus cm64 25.1661 (+2.9916 worse, p = 0.00142, Holm 0.00285; cm64 W/T/L 27/1/52) and RPQ 25.2160 (+3.0415 for RPQ; p = 0.0119, Holm 0.0358). The loss is concentrated in Condition A: cm64 31.2945, RPQ 31.4132 (cm64 −0.1187 vs RPQ, not significant after Holm), Fixed-C2 25.2949 (+5.9996 for cm64, p = 5.21×10⁻⁵, Holm 0.00026). In Condition B the three policies are statistically tied (cm64 19.0377, RPQ 19.0189, Fixed 19.0542; cm64 vs Fixed −0.0165). The mechanism is visible in the trust region and the trained residual: under Condition A, b_cap = 0 and cm64's residual is negative, so the executed reserve is floored at 0, making cm64 behave like RPQ (zero reserve). On ghent-unseen Condition A, a constant reserve of 0.20 is worth > 6 points, but the learned policy never proposes it. At the same time, Fixed-C2 pays a fairness cost: on ghent_unseen its worst-final node age is 5.5538 and mean age 3.3837, versus cm64 5.0234 and 3.0867, and worst-age-max 149.16 vs 127.46. Fixed-C2 wins the primary SLA metric here at the expense of node age, while cm64 dominates it on fairness. We report this as a genuine generalization failure of the learned residual outside the training physics, not as noise.

![Figure 4. Knockout attribution and Condition-B safety.](figures/fig4_knockout_and_condB_safety.svg)

### F. Summary of Empirical Picture

Taken together: (i) the safe residual cures the physics-flip collapse and transfers to most unseen splits, with statistically strong wins against Fixed-C2 and wins against RPQ on the two splits where reservation state matters most (crossnode and large-N); (ii) the overall gain over RPQ is small (0.10 points), the nominal test split and IoT are ties, and ghent is a real loss; (iii) two-timescale cadence is necessary for the gain; (iv) the node head carries the large-N gain; (v) Condition-B safety and fairness hold relative to RPQ, with minor regressions; and (vi) causal identifiability is high, yet the out-of-fold causal-oracle ceiling on Condition B is negative.

---

## VI. Zero-Dependency Pure-Java Deployment and Latency Scaling

To test whether the actor is deployable outside the Python research stack, we implemented a pure-JDK port under `v2/java_bridge/`: five Java sources plus a README—`MiniJsonParser.java` (self-contained RFC-8259 parser), `RuleProactiveQueue.java` (pure-`double` base policy and trust-region functions), `ShadowNetV2Inference.java` (loads the JSON actor, validates every tensor shape and the 6,023-parameter count, runs the fused GRU, context/reservation head, and shared node MLP in `double`, and applies cadence and trust region), `VerifyJavaParity.java` (parity and latency verifier), and `IFogSim2ShadowNetAdapter.java` (standalone iFogSim2 seam). The build uses the repository-local JDK 21.0.12.1 (Temurin/OpenJDK 21.0.12.1+1-LTS): `javac -Xlint:all` exits 0 with zero output and zero warnings in 1.785 s; `java VerifyJavaParity` exits 0 in 7.392 s; the Python wrapper wall time is 14.224 s. There are no external JARs, no Maven/Gradle, and no edits to the `sim/` tree; all 20/20 checks pass with zero defects.

**Cross-language parity.** The parity fixture is a synthetic, seed-2026 JSON file (21,376,286 bytes; SHA-256 `4229d5518ee0b76ca7980f10b71eb60e4d988668b7f2724ca50e336881dd8bd5`; regenerated on demand and excluded from version control) containing 16 scenarios: N ∈ {6, 32, 64, 100} × Condition ∈ {A, B} × cadence ∈ {M64, M1}, each with 130 stateful ticks. The pure-Java output is compared against the pure-NumPy JSON reference across all ten fields (mu_rb, rb_base, delta_rb, rb_eff, delta_rb_exec, delta_n_raw, delta_b_raw, delta_n, delta_b, h_next). The maximum absolute difference over 497,120 scalar values is 3.3306690738754696×10⁻¹⁶ (all below the 10⁻⁶ gate); per-N maxima are 3.3307×10⁻¹⁶ (N = 6), 2.2204×10⁻¹⁶ (N = 32), 2.2204×10⁻¹⁶ (N = 64), and 2.2204×10⁻¹⁶ (N = 100). Field maxima overall are at most 3.3307×10⁻¹⁶ (GRU next state); other fields range from 6.94×10⁻¹⁷ to 2.22×10⁻¹⁶. With output heads zeroed, all eight step-0 zero-head RPQ cases match exactly on actions (0.0 difference) with h_next difference 1.6653×10⁻¹⁶ over 1,096 scalar values. Both Python and Java count 6,023 actor parameters (GRU 4,992; reservation head 33; context head 396; node MLP 602).

**Latency scaling.** Table V and Figure 5 report warmed-JVM per-call latency of `ShadowNetV2Inference.step` measured single-threaded with `System.nanoTime()`, 5,000 warmup calls and 20,000 timed calls per N, nearest-rank percentiles. Mean latency grows sub-linearly with node count: 0.011327 ms at N = 6 (p50 0.009, p95 0.018, p99 0.0327), 0.038462 ms at N = 32 (p50 0.0312, p95 0.0613, p99 0.0945), 0.072420 ms at N = 64 (p50 0.0583, p95 0.1207, p99 0.1765), and 0.109502 ms at N = 100 (p50 0.0892, p95 0.1872, p99 0.2666). Amortized over a 64-tick decision interval, per-tick cost is 0.177, 0.601, 1.132, and 1.711 µs for N = 6, 32, 64, 100; per-call latency means span 0.011327–0.109502 ms (11–110 µs) and p99 spans 0.0327–0.2666 ms (32.7–266.6 µs) across N = 6–100. For reference, the fresh pure-NumPy actor (batch size 1, 100 warmup + 2,000 timed calls, torch absent) averages 0.049409 ms at N = 6 (p50 0.0417, p99 0.100005) and 0.044864 ms at N = 32 (p50 0.0444, p99 0.065312), corresponding to 0.772 and 0.701 µs amortized per tick. These are actor-forward microbenchmarks on one host with synthetic probe vectors, not end-to-end simulator rollouts; they establish feasibility, not production latency guarantees.

**iFogSim2 seam and scope.** `IFogSim2ShadowNetAdapter.java` maps causal edge telemetry to the same observations, evaluates the actor at (M_rb, M_node) = (64, 64) with the trust region on macro boundaries, and maps (rb_eff, delta_n, delta_b) to per-edge multiplicative weights and integer grants, falling back to pure RPQ when weights are absent. It compiles without the `sim/` tree on the classpath and is intended for a caller-side hook into `BackfillSim.run(SimParams, SchedulingPolicy, outDir, runName)`. We intentionally did not modify `sim/` or execute a real `BackfillSim` run in this wave, because doing so would break the V1 11/11 SHA-256 freeze [1], [2]. Consequently, all locked-test results come from the Python unified kernel/twin, with V1 Gate 2 parity (7.1054×10⁻¹⁵) established against the frozen V1 physics reference rather than against a newly wired Java simulator. Because the Java bridge itself matched the JSON reference on synthetic fixtures only and never accessed locked splits, its scope is cross-language numerical reproducibility of the actor, not an independent re-evaluation; the adapter seam is the integration point for future end-to-end iFogSim2 validation.

#### Table V — Inference Contract, Footprint, Amortization, JVM Deployment, and Reproducibility Seal

| Item | Value / evidence | Source |
|---|---|---|
| Actor parameters (exported JSON weight count) | 6,023 (GRU 4,992 + head_rb 33 + head_ctx 396 + node_mlp 602); checkpoint state dict total with critics 21,644 | v22c_pilot_receipt.json; JSON recount |
| PT-vs-JSON forward parity (dry-run) | max abs diff 7.011217717511897e-08 (delta_rb 2.980e-09, delta_n 7.955e-09, delta_b 1.216e-08, h 7.011e-08; tol 1e-6) | locked receipts, json_vs_pt_forward_parity dryrun-verified |
| PT-vs-JSON rollout parity (dry-run, 2 Val slots) | SLA 0.0; all fields max 4.597215219614981e-09; by variant all 0.0 for cm64, m1, rb_only, node_only | locked receipts |
| V2.2c vs receipts (dry-run) | pt_torch max abs diff 1.6465e-09; json_numpy 6.2516e-09; SLA/pillars/ages 0.0 both | pre-unlock QA dry-run |
| V1 Gate 2 physics parity | max abs diff 7.105427357601002e-15 over 18 episodes (target < 1e-6) | phase1_gate_receipts.json |
| V1 freeze guard / Gate 1 | 11/11 model SHA-256 match; GATE1 n_models 11, mismatches [] | v1_freeze_guard.json; phase1_gate_receipts.json |
| GATE 5 JSON parity / GATE 7 zero test leakage | 1.5893328164651166e-07 (100 seq); leaked_paths [] (allowlist 67) | phase1_gate_receipts.json |
| Checkpoint hashes | pt b799af3749d994c3664c27a6786f8c3939be211ea98d0474001a6eb680e472ed (100,866 B); json 55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a (164,059 B); json sha256_self 9103db2695c3e6d75bd262f9123f8648e7d687befd2cabc83623b2689668a567 | SHA-256 recomputed |
| Evaluator / manifest / track receipts | evaluator 1f0d4a2f57964c0fdd9fdcb03aa51477c4231caaaad1d403e4d54a615f2a46f7 (90,907 B); manifest efdb5b3bcc1c97f6733e09c07658f40ad8ceee475122bc996c49b47262a6c975 (63,187 B); trackA da64893fe50f824be27b8e7b39a75aa928f66b1b3b59243e4ac08b26d7751da4 (1,912,403 B); trackB 30e9de9e0baa86a98aae0b4bb1000467a5fd3e00a1773b88eddd0c61508fcfc5 (1,902,064 B) | SHA-256 recomputed |
| Pre/post-unlock git diff | raw diff 914,053 B SHA-256 ae7a1482b3d4add42d2097a3f7ac5db95aaa7954db6912cee6d0d77dbb76a4e2 (identical); 19 pinned files zero drift; 11/11 V1 freeze guard; checkpoint hashes identical | locked receipt immutability |
| Locked-test walls / load | trackA 1000.362 s, trackB 965.847 s, parallel overall 1000.362 s; 6 passes/slot; 440 slots; 0 NaN; stderr 0 B both; exit codes not captured (disclosed); peak RSS 617.914 / 616.195 MB > 600 MB soft target | locked receipts + stdout/stderr logs |
| Locked-test backend | json_numpy; pt_loaded_in_locked_test false; torch_imported false; forward/rollout parity = embedded dry-run evidence (not freshly run in locked test) | locked receipts |
| Gap reduction / key gains | (6.504145293695 − 0.070966504)/6.504145293695 = 98.9089% (vs u30 best 94.0898%); V2.2c u40 N32 44.6242 is 0.1073 below RPQ 44.7315; Val CondB oracle negative (−0.74264) | Phase-2 derived |
| Pure-Java bridge toolchain / build | repo-local JDK 21.0.12.1 (javac 21.0.12.1; OpenJDK 21.0.12.1 2026-08-18 LTS, Temurin-21.0.12.1+1-LTS); zero-dependency 5 Java sources + README, 0 external JARs; javac -Xlint:all rc 0, stdout 0 B, stderr 0 B, warnings 0 (compile wall 1.785 s); java VerifyJavaParity rc 0 (wall 7.392 s); Python wrapper wall 14.224 s | v2_java_bridge_parity_receipt.json; README |
| Pure-Java actor / checkpoint verification | 6,023 actor params in both Python and Java; checkpoint JSON 164,059 B; checkpoint state dict with critics 21,644; Java verify output sha256 b9c945daac6d4df8fb9326b5813367e08ffcb7c06a6ff4c0136c4aa596458de5 (10,372,753 B, overall_pass true) | java bridge receipt |
| Cross-language parity (pure-Java vs pure-NumPy JSON actor) | 16 scenarios × 130 stateful ticks; all 10 output fields max abs diff 3.3306690738754696e-16 (< 1e-6); Python independent recheck 497,120 scalars all pass, max 3.3306690738754696e-16 | java bridge receipt |
| Parity by N (max abs diff delta_rb / rb_eff / delta_n / delta_b / h_next) | N=6: 2.220446049250313e-16 / 5.551115123125783e-17 / 4.163336342344337e-17 / 8.326672684688674e-17 / 3.3306690738754696e-16; N=32: 1.1102230246251565e-16 / 8.326672684688674e-17 / 6.938893903907228e-17 / 9.71445146547012e-17 / 2.220446049250313e-16; N=64: 1.6653345369377348e-16 / 0.0 / 5.551115123125783e-17 / 1.1102230246251565e-16 / 2.220446049250313e-16; N=100: 1.6653345369377348e-16 / 0.0 / 6.938893903907228e-17 / 1.1102230246251565e-16 / 2.220446049250313e-16 (all < 1e-6) | java bridge receipt parity.by_N |
| Step-0 zero-head RPQ actions | 8 cases; max abs diff actions 0.0 (exact); h_next max 1.6653345369377348e-16 (< 1e-6); 1,096 scalar values checked | java bridge receipt |
| Warmed-JVM per-call latency N=6 (ms; 5000 warmup + 20000 timed) | mean 0.011327; p50 0.009; p95 0.018; p99 0.0327; amortized /64 = 0.000177 ms (0.177 µs) | java bridge receipt latency.benchmark["6"] |
| Warmed-JVM per-call latency N=32 (ms) | mean 0.038462; p50 0.0312; p95 0.0613; p99 0.0945; amortized /64 = 0.000601 ms (0.601 µs) | java bridge receipt |
| Warmed-JVM per-call latency N=64 (ms) | mean 0.072420; p50 0.0583; p95 0.1207; p99 0.1765; amortized /64 = 0.001132 ms (1.132 µs) | java bridge receipt |
| Warmed-JVM per-call latency N=100 (ms) | mean 0.109502; p50 0.0892; p95 0.1872; p99 0.2666; amortized /64 = 0.001711 ms (1.711 µs) | java bridge receipt |
| Pure-NumPy per-call latency N=6 (ms, B=1, 100 warmup + 2000 iters) | mean 0.049409; p50 0.041700; p99 0.100005; max 0.239300; std 0.016913; amortized /64 = 0.000772 ms | fresh audit run; torch absent |
| Pure-NumPy per-call latency N=32 (ms, B=1) | mean 0.044864; p50 0.044400; p99 0.065312; max 0.766900; std 0.017609; amortized /64 = 0.000701 ms | fresh audit run; torch absent |
| Pure-Java bridge reproducibility / scope | v2/tests/verify_java_bridge_parity.py (65,919 B, sha256 84cf1421d101986d089dd25228796b0c0dc956ce76d50044e13549b096f1d8ce) builds synthetic fixtures (seed 2026, 21,376,286 B, sha256 4229d5518ee0b76ca7980f10b71eb60e4d988668b7f2724ca50e336881dd8bd5, external_dataset_access false; scratch EXCLUDED from commit), compiles/runs VerifyJavaParity, writes receipt; IFogSim2ShadowNetAdapter.java is standalone seam for BackfillSim.run(SimParams, SchedulingPolicy, outDir, runName) with no sim/ edits; real BackfillSim Java evaluation not run; no locked-test split access | java bridge receipt; README |
| Limitations | single seed 101; JSON backend dry-run-verified parity (PT not loaded); x8 non-CONTRACT; Train-A derated positive headroom +11.6183/+1.5214; CondB oracle negative; test_N32 alias N64+N100 (no literal N=32); iot 60x only; legacy/aux excluded; pure-Java bridge parity verified on synthetic fixtures only (real BackfillSim.run Java evaluation not run; sim/ untouched); peak RSS > 600 MB soft target | honesty lists |

![Figure 5. Pure-Java deployment: latency scaling and cross-language parity.](figures/fig5_jvm_latency_scaling_and_parity.svg)

---

## VII. Discussion, Limitations, and Threats to Validity

**What works and what does not.** The evidence supports a narrow, mechanistic claim. Starting from RPQ, a 6,023-parameter causal residual trained with a safe trust region and two-timescale cadence improves locked-test SLA_v3 by a statistically secure but modest 0.1009 points overall, driven by crossnode (−0.2897) and large-N (−0.1663). Against the simpler constant-reservation baseline Fixed-C2, the overall gain is larger (−1.4813) and holds on three of five splits, but Fixed-C2 beats both learned and rule policies on ghent_unseen by 2.99 points for cm64 and 3.04 for RPQ because Condition-A ghent strongly rewards positive reservation while RPQ and cm64 execute zero. The learned policy is therefore not universally dominant; it is best understood as a safe residual refinement of RPQ that transfers under some distribution shifts and fails under others. A practical corollary is that a deployment should keep both the rule and constant-reserve fallbacks selectable by an observed condition indicator; here g10 alone separates the conditions with AUC 1.0, though the policy was not trained to exploit it for positive Condition-A reservation.

**Causal ceiling.** The identifiability analysis explains why gains are not larger. Condition A offers large static headroom (2.4932) and causal telemetry identifies where it lies (oracle captures +2.0240, 81.18%), yet the trained residual stays at zero reserve on Condition A because its learned tendency is negative and the trust region floors at 0. That is a training-signal/exploration limitation, not an observability limitation, and it directly explains the ghent Condition-A loss: the policy could in principle reserve more (bounds permit [0, 0.45]), but never learned to. Conversely, on Condition B, out-of-fold oracle selection is negative (−0.7426), which indicates that static-grid reservation decisions conditioned on causal telemetry do not reliably realize the theoretical 0.8375 headroom, likely because the beneficial decisions depend on dynamics and long-horizon queue evolution that one-shot slot-level classification does not capture. This ceiling is specific to our pre-specified classifier, static-grid lookup approximation, and observation contract; broader function classes might improve it, but they would require new validation.

**Limitations and threats to validity.**

- *Internal validity: single seed and one-shot test.* All reported learning runs use seed 101. Confidence intervals are paired episode-cluster bootstrap intervals over 440 slots and quantify test-split sampling uncertainty, not training-seed variability. The locked test was executed once; no re-runs were performed, and the checkpoint was selected on 160 validation slots with guard rules (the selection guard thresholds were looser than the strict GO thresholds for Condition B). The V2.1.4b site results are single-slot, single-seed proofs of life. No claim of seed-robust dominance is made.
- *Construct validity: metrics and scope.* SLA_v3 is an equal-weight additive sum of five loss pillars; other trade-offs are possible, and node-age fairness is reported separately rather than optimized jointly. The primary scope excludes 240 auxiliary locked slots (legacy suites without `capacity.csv`, IoT 1×/10×), evaluates IoT only at the 60× time-scale, and uses `test_N32` as an alias for N = 64 and N = 100; no literal N = 32 locked test exists. Cross-condition generalization beyond these splits is untested.
- *External validity: synthetic physics and training distribution.* Capacity, outage, and regime generators are procedural and anchored to validation ranges; the faulty/derated capacity bands are narrow and not sensitivity-swept. Real-trace fraction is 1.0 for the training pool, but the joint capacity/outage processes are simulated. Validation has only two node counts (N = 6, 32) across eight strata, while locked test includes N = 64, 100 zero-shot transfers, which are exactly where the largest wins occur. A production deployment may diverge further from both training and validation distributions.
- *Statistical validity.* Holm adjustment covers the pre-specified family of five splits per pair and scope type; it does not adjust across the many secondary endpoints (pillars, fairness, ablations, Module D, validation). Bootstrap percentiles on small clusters (20 episodes for IoT) are approximate. The overall 440-slot p-values have no p_Holm because that scope is outside the five-split family. W/T/L counts use a 10⁻⁶ tie tolerance and are descriptive. We avoid claiming equivalence from non-significant tests: the test and IoT results are reported as statistically indistinguishable and practically tied, not as evidence of equality.
- *Implementation caveats.* Node feature x8 is non-CONTRACT and unchanged; the JSON backend was used for locked test with only dry-run PyTorch parity; the peak RSS of the locked evaluation (617.9/616.2 MB) slightly exceeds the 600 MB soft target; the `.pt` checkpoint was not loaded in the locked run; and the Java adapter has no end-to-end `BackfillSim` execution yet. The Java latency and parity measurements use synthetic fixtures in one JVM on one host, and pure-NumPy reference latency is a separate microbenchmark; neither substitutes for end-to-end simulator profiling. We did not run `sim/build.ps1` or modify the iFogSim2 vendor tree.
- *Conclusion validity.* The overall RPQ margin (0.10 points) is small relative to the scale of SLA_v3 (mean 36.3, std 46.1) and to split heterogeneity; its practical significance depends on the deployment cost of adding a learned actor. The evidence supports a conditional, split-aware benefit and documents conditions under which the rule or a static baseline is preferable. No universal superiority is claimed.

**Deployment considerations.** The actor's small footprint (164 KB JSON, 6,023 parameters) and 0.011–0.110 ms pure-Java inference make it cheap relative to macro-tick budgets; the dominant integration risk is observational, mapping real telemetry to the causal contract without leaking future or privileged information, and validating the adapter inside iFogSim2's scheduling seam. We recommend deploying the residual only where a frozen validation protocol like the one in Section IV can be reproduced, with an RPQ fallback available by construction (zeroing the actor heads recovers RPQ exactly at step 0 and, for zero-init outputs, at any step).

---

## VIII. Conclusion and Reproducibility Artifact

We presented Shadow-Causal Edge Scheduling V2, a complete study of safe residual reinforcement learning for dual-queue edge scheduling under causal partial observability. The 6,023-parameter ShadowNet-V2 actor, trained with grouped Monte-Carlo GRPO, a Tobit censored-Gaussian reservation policy, two-timescale cadence, and a physics-aligned safe trust region, cures the Condition-B collapse of earlier pilots and achieves a statistically strong but modest improvement over RPQ on a one-shot 440-slot locked test (36.3388 versus 36.4398, −0.1009, p = 2.70×10⁻⁸), with clear wins on crossnode and large-N, ties on test and IoT, and an honest loss on ghent_unseen versus Fixed-C2. Validation closes 98.91% of the prior gap; causal identifiability reveals high predictability of condition and reservation direction alongside a negative out-of-fold oracle ceiling on Condition B. The JSON export is reproduced by a zero-dependency pure-Java port to 3.33×10⁻¹⁶ and runs in 0.011–0.110 ms per actor call for N = 6–100, with an iFogSim2 adapter seam ready for future end-to-end integration. We release the complete provenance so that every number in this paper traces to a frozen receipt.

**Reproducibility artifact.** The sealed repository state is branch `v2-adapter-ai`, commit `71f848495b888662249ee1f68dda9c9e132b46a2` (short `71f8484`), tag `v2-paper-lock-2026` (annotated tag object `fbb337db...`), built on the pre-unlock base commit `cbf426ac`. Canonical sources on disk (all under `C:/MMT_261`):

- This manuscript: [`paper_v2/shadow_causal_edge_scheduling_v2.tex`](shadow_causal_edge_scheduling_v2.tex), [`paper_v2/references.bib`](references.bib), `paper_v2/shadow_causal_edge_scheduling_v2.pdf`, `paper_v2/PAPER_V2_FULL.md`, and figures under `paper_v2/figures/` (`fig1_architecture_two_timescale.{pdf,svg}`, `fig2_generalization_arc_and_identifiability.{pdf,svg}`, `fig3_locked_test_forest_plot.{pdf,svg}`, `fig4_knockout_and_condB_safety.{pdf,svg}`, `fig5_jvm_latency_scaling_and_parity.{pdf,svg}`).
- Evidence bundle: [`../docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md`](../docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md) (50,654 bytes, SHA-256 `51c75982a96c50eddad5923aa34227671c6783148754b4fc47a5bf00a2a57d3b`).
- Canonical locked-test receipt: [`../v2/reports/v2_final_locked_test_receipt.json`](../v2/reports/v2_final_locked_test_receipt.json) (74,955 bytes, SHA-256 `9d45c75c59d550c0eb031a3644a103d3d2b1682d456df4a45434754f24460bdd`).
- Pure-Java parity receipt: [`../v2/reports/v2_java_bridge_parity_receipt.json`](../v2/reports/v2_java_bridge_parity_receipt.json) (18,827 bytes, SHA-256 `fe0295a961ae1c8865ef1c627777659a2eb9c31d727a86906300375a6c5efac5`); bridge sources in [`../v2/java_bridge/`](../v2/java_bridge/); parity driver [`../v2/tests/verify_java_bridge_parity.py`](../v2/tests/verify_java_bridge_parity.py).
- Supporting receipts: [`v22c_pilot_receipt.json`](../v2/reports/v22c_pilot_receipt.json), [`v22c_physics_identifiability_receipt.json`](../v2/reports/v22c_physics_identifiability_receipt.json), [`v214_proof_of_life_receipt.json`](../v2/reports/v214_proof_of_life_receipt.json), [`v22b_pilot_receipt.json`](../v2/reports/v22b_pilot_receipt.json), [`v22_pilot_receipt.json`](../v2/reports/v22_pilot_receipt.json), [`v212_audit_m2a_m3.json`](../v2/reports/v212_audit_m2a_m3.json), [`phase1_gate_receipts.json`](../v2/reports/phase1_gate_receipts.json), all under `v2/reports/`.
- Selected checkpoint: [`../v2/checkpoints/v22c_pilot_best.json`](../v2/checkpoints/v22c_pilot_best.json) (164,059 bytes, SHA-256 `55c14de8...`) and [`../v2/checkpoints/v22c_pilot_best.pt`](../v2/checkpoints/v22c_pilot_best.pt) (100,866 bytes, SHA-256 `b799af37...`); evaluator [`../v2/eval/eval_v2_final_locked_test.py`](../v2/eval/eval_v2_final_locked_test.py) (90,907 bytes, SHA-256 `1f0d4a2f...`).
- Build spec for this manuscript: [`build_spec.json`](build_spec.json).

**Key commands (from repository root).** Python commands use `.venv_rl\Scripts\python.exe` with `PYTHONDONTWRITEBYTECODE=1`.

- Recompile the manuscript with Tectonic 0.17.0: `tectonic.exe paper_v2/shadow_causal_edge_scheduling_v2.tex` (run twice to resolve cross-references). Tectonic path: `C:/Users/USER/AppData/Local/Programs/Tectonic/tectonic.exe`.
- Rebuild and verify the pure-Java bridge: `tools\jdk-21.0.12.1+1\bin\javac.exe -Xlint:all -d v2\java_bridge\build v2\java_bridge\*.java`, then run `java -cp v2\java_bridge\build VerifyJavaParity` with fixture/weights arguments documented in [`../v2/java_bridge/README.md`](../v2/java_bridge/README.md).
- Regenerate parity fixtures and receipts: `.venv_rl\Scripts\python.exe v2\tests\verify_java_bridge_parity.py`.
- Integrity checks: `git rev-parse HEAD` (expect `71f8484...`); `git rev-parse v2-paper-lock-2026`; verify 11/11 V1 freeze-guard model hashes and the raw `git diff` digest `ae7a1482...` (docs in the evidence bundle, Section 7). Locked-test re-execution is intentionally not part of routine reproduction because the test is one-shot by protocol; the frozen per-slot receipts and the audit recomputation recipe in the evidence bundle are the reference.

No locked data were accessed, no training was re-run, and no existing receipts were modified in preparing this manuscript.

---

## References

1. H. Gupta, A. Vahid Dastjerdi, S. K. Ghosh, and R. Buyya, "iFogSim: A toolkit for modeling and simulation of resource management techniques in the Internet of Things, edge and fog computing environments," *Software: Practice and Experience*, vol. 47, no. 9, pp. 1275–1296, 2017.
2. S. Pallewatta, V. Kostakos, and R. Buyya, "iFogSim2: An extended iFogSim simulator for mobility, clustering, and microservice management in edge and fog computing environments," *Journal of Systems and Software*, vol. 190, p. 111351, 2022.
3. W. Shi, J. Cao, Q. Zhang, Y. Li, and L. Xu, "Edge computing: Vision and challenges," *IEEE Internet of Things Journal*, vol. 3, no. 5, pp. 637–646, 2016.
4. M. Satyanarayanan, "The emergence of edge computing," *Computer*, vol. 50, no. 1, pp. 30–39, 2017.
5. K. Ha, Z. Chen, W. Hu, W. Richter, P. Pillai, and M. Satyanarayanan, "Towards wearable cognitive assistance," in *Proc. MobiSys*, 2014, pp. 68–81.
6. D. Lifka, "The ANL/IBM SP scheduling system," in *Job Scheduling Strategies for Parallel Processing (JSSPP)*, LNCS 949. Springer, 1995, pp. 295–303.
7. S. Floyd and V. Jacobson, "Random early detection gateways for congestion avoidance," *IEEE/ACM Trans. Netw.*, vol. 1, no. 4, pp. 397–413, 1993.
8. L. S. Brakmo, S. W. O'Malley, and L. L. Peterson, "TCP Vegas: New techniques for congestion detection and avoidance," in *Proc. ACM SIGCOMM*, 1994, pp. 24–35.
9. J. Gettys and K. Nichols, "Bufferbloat: Dark buffers in the Internet," *ACM Queue*, vol. 9, no. 11, pp. 40–54, 2011.
10. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," *arXiv:1707.06347*, 2017.
11. J. Schulman, S. Levine, P. Moritz, M. Jordan, and P. Abbeel, "Trust region policy optimization," in *Proc. ICML*, PMLR 37, 2015, pp. 1889–1897.
12. J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "High-dimensional continuous control using generalized advantage estimation," in *Proc. ICLR*, 2016.
13. K. Cho et al., "Learning phrase representations using RNN encoder–decoder for statistical machine translation," in *Proc. EMNLP*, 2014, pp. 1724–1734.
14. Z. Shao et al., "DeepSeekMath: Pushing the limits of mathematical reasoning in open language models," *arXiv:2402.03300*, 2024.
15. J. Tobin, "Estimation of relationships for limited dependent variables," *Econometrica*, vol. 26, no. 1, pp. 24–36, 1958.
16. S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.
17. F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, 1945.
18. B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York: Chapman & Hall/CRC, 1993.
19. L. P. Kaelbling, M. L. Littman, and A. R. Cassandra, "Planning and acting in partially observable stochastic domains," *Artificial Intelligence*, vol. 101, no. 1–2, pp. 99–134, 1998.
20. V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, vol. 518, no. 7540, pp. 529–533, 2015.
21. M. Hausknecht and P. Stone, "Deep recurrent Q-learning for partially observable MDPs," in *AAAI Fall Symposium*, 2015.
22. M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Poczos, R. Salakhutdinov, and A. Smola, "Deep sets," in *Advances in Neural Information Processing Systems*, vol. 30, 2017.
23. J. Pearl, *Causality: Models, Reasoning, and Inference*, 2nd ed. Cambridge, U.K.: Cambridge University Press, 2009.
24. R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. Cambridge, MA, USA: MIT Press, 2018.
25. J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Computing Surveys*, vol. 46, no. 4, pp. 44:1–44:37, 2014.

*Note on citation numbering:* inline bracket numbers above follow the order in this reference list, which matches the BibTeX ordering of `references.bib`; the LaTeX version resolves the same keys automatically through IEEEtran.bst.
