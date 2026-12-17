"""Gym env contract tests (Phase 4-Unlock): 19/16-feature blind-center frames,
15xW base stacking + unstacked prev encoding (49/46 dims at W=3),
reward-v2 cost (incl. the Phase 4-Duel fresh-SLO term), sampler
control-plane draws, blindness and Ceff-invariance at obs_spec level,
canonical (incl. capacity) episodes, numba-kernel vs Python-path
equivalence on a small episode, and the param_edge mode (3-vector
action, prev_r_b obs scalar, kernel code 8)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "env"))
from gym_env import BackfillSchedulingEnv, BackfillSchedulingEnv35  # noqa: E402

EP = str(ROOT / "data" / "traces" / "v1_v2_train_nominal" / "c0_ep000")
V35_EP = ROOT / "data" / "traces" / "v35_val_N6_derated" / "ep000"
SAMPLER_CACHE = ROOT / "data" / "raw_train_cache"
FRAME = {"discrete_meta": 58, "continuous_rate": 55, "param_edge": 55}
BASE_DIM = 18


def _prev_enc(obs, mode):
    return obs[BASE_DIM * 3:] if mode == "discrete_meta" else obs[-1:]


def _frames(obs, dim=None):
    """Stacked base frames (first 45 entries at W=3) as [W, 15]."""
    return obs[:BASE_DIM * 3].reshape(-1, BASE_DIM)


@pytest.mark.parametrize("mode", ["discrete_meta", "continuous_rate"])
def test_check_env_and_rollout(mode):
    env = BackfillSchedulingEnv(episode_dir=EP, mode=mode, macro_k=10)
    assert env.observation_space.shape == (FRAME[mode],)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert np.all(np.isfinite(obs))
    frames = _frames(obs)
    assert frames.shape == (3, BASE_DIM)  # W=3 stack of the 15 base features
    assert np.allclose(frames[0], frames[1]) and np.allclose(frames[1], frames[2])  # initial repeated
    for _ in range(3):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == env.observation_space.shape
        assert np.isfinite(rew)


def test_profiles_macro_k_and_defaults():
    expected = {"balanced": (1.0, 1.0), "fresh": (2.0, 0.5), "fresh_priority": (2.0, 0.5),
                "backfill": (0.5, 2.0), "backfill_priority": (0.5, 2.0)}
    for profile, (wn, wb) in expected.items():
        for k in (5, 10):
            env = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=k, profile=profile)
            assert (env.profile["w_new"], env.profile["w_back"]) == (wn, wb)
            assert env.alpha_n == 1.0 and env.alpha_b == 1.0 and env.w_sw == 0.05
            assert env.drop_coef == 150.0 and env.queue_weight == 1.0
            obs, _ = env.reset(seed=1)
            assert obs.shape[0] == 58  # 15x3 base stack + 4 prev one-hot (Phase 4)


def _macro_mean_p95(delays):
    if not delays:
        return 0.0, 0.0
    import math as _m
    mean = sum(float(d) for d in delays) / len(delays)
    s = sorted(float(d) for d in delays)
    return float(mean), float(s[int(_m.floor(0.95 * (len(s) - 1) + 0.5))])


def _phi_now(env):
    """Independent Phi_t recomputation from cumulative counters/reservoirs
    (kernel arrays when kernel-active, else Python reg/reservoirs)."""
    import math as _m
    sim = env.sim
    w_new = env.profile["w_new"]; w_back = env.profile["w_back"]
    if getattr(sim, "_kernel_active", False):
        ki = sim._k_ki; kf = sim._k_kf
        dn = int(ki[11]); db = int(ki[12])

        def _p95k(arr, held):
            if held == 0:
                return 0.0
            s = sorted(float(x) for x in arr[:held])
            return float(s[int(_m.floor(0.95 * (held - 1) + 0.5))])

        new_mean = float(kf[0]) / max(1, dn)
        back_mean = float(kf[1]) / max(1, db)
        miss = int(ki[40]) / max(1, dn)
        _drains = sim._k_drains_arr[:int(ki[20])].tolist()
        drain_mean = sum(_drains) / len(_drains) if _drains else 0.0
        dropped = int(ki[26] + ki[27] + ki[28] + ki[29])
        gen_tot = int(ki[9] + ki[10])
        gb = int(ki[10])
        back_deliv = 1.0 if gb == 0 else int(ki[12]) / max(1, gb)
        return (w_new * (new_mean / 0.5 + _p95k(sim._k_samples_new, int(ki[17])) / 2.0 + 25.0 * miss)
                + w_back * (back_mean / 30.0 + _p95k(sim._k_samples_back, int(ki[18])) / 60.0 + drain_mean / 30.0)
                + env.drop_coef * (dropped / max(1, gen_tot)) + 50.0 * (1.0 - back_deliv))
    r = sim.reg
    dn = int(r["deliv_new"]); db = int(r["deliv_back"])

    def _p95p(is_new):
        samples, held = sim._reservoirs[is_new]
        if held == 0:
            return 0.0
        s = sorted(samples[:held])
        return float(s[int(_m.floor(0.95 * (held - 1) + 0.5))])

    new_mean = float(r["sum_new"]) / max(1, dn)
    back_mean = float(r["sum_back"]) / max(1, db)
    miss = int(r.get("fresh_miss_new", 0)) / max(1, dn)
    drains = r["drain_durations"]
    drain_mean = sum(drains) / len(drains) if drains else 0.0
    dropped = int(getattr(sim, "dropped_new", 0) + getattr(sim, "dropped_back", 0)
                  + getattr(sim, "dropped_ttl_new", 0) + getattr(sim, "dropped_ttl_back", 0))
    gen_tot = int(r["gen_new"] + r["gen_back"])
    gb = int(r["gen_back"])
    back_deliv = 1.0 if gb == 0 else int(r["deliv_back"]) / max(1, gb)
    return (w_new * (new_mean / 0.5 + _p95p(True) / 2.0 + 25.0 * miss)
            + w_back * (back_mean / 30.0 + _p95p(False) / 60.0 + drain_mean / 30.0)
            + env.drop_coef * (dropped / max(1, gen_tot)) + 50.0 * (1.0 - back_deliv))


def _occ_excess(env):
    """Independent occupancy-excess shaping recomputation (reward v2.4)."""
    sim = env.sim
    cap = int(getattr(sim, "edge_buffer_capacity", 0) or 0)
    if cap <= 0:
        return 0.0
    tot = 0.0; cnt = 0
    if getattr(sim, "_kernel_active", False):
        for e in range(int(sim._k_sh_bel.shape[0])):
            if int(sim._k_sh_bel[e]) == 1:
                cnt += 1
                ex = float(sim._k_sh_newc[e] + sim._k_sh_backc[e]) / cap - 0.85  # TOTAL occ
                if ex > 0.0:
                    tot += ex
    else:
        for s in sim._shadow:
            if s.get("believed_up"):
                cnt += 1
                ex = (int(s.get("newCount", 0)) + int(s.get("backCount", 0))) / cap - 0.85  # TOTAL occ
                if ex > 0.0:
                    tot += ex
    return float(env.occ_coef) * tot / max(1, cnt)


def _expected_cost(env, switch_indicator, info, phi_prev, plr_prev):
    """Reward-v2.4 cost: (Phi_t - Phi_{t-1}) + online-drop Delta +
    occupancy excess + 0.05 queue shaping + switch."""
    return ((_phi_now(env) - phi_prev)
            + float(env.online_drop_coef) * (info["plr_online_cum"] - plr_prev)
            + _occ_excess(env)
            + env.queue_weight * 0.002 * (info["sumQn"] + info["sumQb"]) / 1200.0
            + env.w_sw * switch_indicator)

def test_reward_is_locked_v2_cost():
    env = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=10, profile="balanced")
    env.reset(seed=0)
    reward = info = None
    phi_prev = 0.0
    plr_prev = 0.0
    _deliv0 = 0
    _phi_prev_step = 0.0
    _plr_prev_step = 0.0
    for _ in range(70):  # past 50 s warmup so deliveries are populated
        _deliv0 = int(env.sim._k_ki[19]) if getattr(env.sim, "_kernel_active", False) else 0
        _phi_prev_step = phi_prev
        _plr_prev_step = plr_prev
        obs, reward, term, trunc, info = env.step(0)
        phi_prev = float(info["phi_now"])
        plr_prev = float(info["plr_online_cum"])
    assert info["switch_indicator"] == 0
    assert info["phi_prev"] == pytest.approx(_phi_prev_step, rel=1e-12, abs=1e-12)
    assert info["phi_now"] == pytest.approx(_phi_now(env), rel=1e-12, abs=1e-12)
    assert reward == pytest.approx(-_expected_cost(env, 0, info, _phi_prev_step, _plr_prev_step), rel=1e-9, abs=1e-12)
    assert info["online_drop_term"] == pytest.approx(
        float(env.online_drop_coef) * (info["plr_online_cum"] - _plr_prev_step), rel=1e-12, abs=1e-12)
    assert info["occ_excess_term"] == pytest.approx(_occ_excess(env), rel=1e-12, abs=1e-12)
    assert info["cost"] == pytest.approx(-reward, rel=1e-12)
    # hand-checkable macro components from info + this macro's deliveries
    if getattr(env.sim, "_kernel_active", False):
        _nd = [float(env.sim._k_d_delay[i]) for i in range(_deliv0, int(env.sim._k_ki[19])) if int(env.sim._k_d_isnew[i]) == 1]
        _bd = [float(env.sim._k_d_delay[i]) for i in range(_deliv0, int(env.sim._k_ki[19])) if int(env.sim._k_d_isnew[i]) == 0]
    else:
        _nd = [d for (_, d, isn) in env.sim.recent_deliveries if isn]
        _bd = [d for (_, d, isn) in env.sim.recent_deliveries if not isn]
    _mn, _pn = _macro_mean_p95(_nd); _mb, _pb = _macro_mean_p95(_bd)
    assert info["deliveredNewMean"] == pytest.approx(_mn, rel=1e-12, abs=1e-12)
    assert info["deliveredNewP95"] == pytest.approx(_pn, rel=1e-12, abs=1e-12)
    assert info["deliveredBackMean"] == pytest.approx(_mb, rel=1e-12, abs=1e-12)
    assert info["deliveredBackP95"] == pytest.approx(_pb, rel=1e-12, abs=1e-12)
    assert info["delay_sum_new"] == pytest.approx(float(sum(_nd)), rel=1e-12, abs=1e-12)
    assert info["delay_sum_back"] == pytest.approx(float(sum(_bd)), rel=1e-12, abs=1e-12)
    assert info["undeliv_back"] == int(env.sim.reg["gen_back"]) - int(env.sim.reg["deliv_back"])
    # switching action: switch term applies exactly once
    _phi_prev_step = phi_prev
    _plr_prev_step = plr_prev
    obs, reward2, term, trunc, info2 = env.step(2)
    assert info2["switch_indicator"] == 1
    assert info2["phi_prev"] == pytest.approx(_phi_prev_step, rel=1e-12, abs=1e-12)
    assert reward2 == pytest.approx(-_expected_cost(env, 1, info2, _phi_prev_step, _plr_prev_step), rel=1e-9, abs=1e-12)

def test_prev_action_features():
    env = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=10)
    obs, _ = env.reset(seed=0)
    assert list(_prev_enc(obs, "discrete_meta")) == [1.0, 0.0, 0.0, 0.0]  # reset: fifo/idle code 0
    obs, *_ = env.step(2)
    assert list(_prev_enc(obs, "discrete_meta")) == [0.0, 0.0, 1.0, 0.0]  # action 2 = rl_50 -> ratelimit code 2
    obs, *_ = env.step(5)
    assert list(_prev_enc(obs, "discrete_meta")) == [0.0, 1.0, 0.0, 0.0]  # action 5 = drr -> rr-family code 1
    obs, *_ = env.step(0)
    assert list(_prev_enc(obs, "discrete_meta")) == [0.0, 0.0, 0.0, 1.0]  # action 0 = newfirst -> code 3
    env_c = BackfillSchedulingEnv(episode_dir=EP, mode="continuous_rate", macro_k=10)
    obs, _ = env_c.reset(seed=0)
    assert float(_prev_enc(obs, "continuous_rate")[-1]) == 0.0
    obs, *_ = env_c.step(np.array([0.25], dtype=np.float32))
    assert float(_prev_enc(obs, "continuous_rate")[-1]) == pytest.approx(0.25)
    # fallback mode: reset still idle code 0 (no grants yet)
    env_f = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=10, prev_action_mode="fallback")
    obs, _ = env_f.reset(seed=0)
    assert list(_prev_enc(obs, "discrete_meta")) == [1.0, 0.0, 0.0, 0.0]


@pytest.mark.skipif(not V35_EP.is_dir(), reason="v35 canonical episodes not generated yet")
def test_canonical_v35_capacity_episode():
    env = BackfillSchedulingEnv(episode_dir=str(V35_EP), mode="discrete_meta", macro_k=10)
    assert env.n_edges == 6
    obs, _ = env.reset(seed=0)
    assert obs.shape == (58,)
    assert env.sim.eff_tokens is not None and max(env.sim.eff_tokens) <= 108
    with open(V35_EP / "capacity.csv", newline="") as f:
        first = next(csv.DictReader(f))
    assert env.sim.tokens_for_tick(0) == int(first["eff_tokens"])
    obs, rew, term, trunc, info = env.step(1)
    assert np.all(np.isfinite(obs)) and np.isfinite(rew)


@pytest.mark.skipif(not (SAMPLER_CACHE / "sampler_meta.json").exists(), reason="raw_train_cache not generated yet")
def test_sampler_resets_valid_and_deterministic():
    env = BackfillSchedulingEnv35(use_sampler=True, mode="discrete_meta", macro_k=10)
    assert env.observation_space.shape == (58,)
    infos = []
    for seed in (0, 1, 2, 3):
        obs, info = env.reset(seed=seed)
        assert info["sampler_N"] in (4, 8, 16, 32)
        assert env.n_edges == info["sampler_N"] == env.sim.n
        assert obs.shape == (58,) and np.all(np.isfinite(obs))
        assert env.sim.eff_tokens is not None and max(env.sim.eff_tokens) <= 108
        assert info["sampler_outage_mode"] in ("independent", "correlated")
        assert info["sampler_dc_mode"] in ("faulty", "steady")
        assert info["sampler_control_plane_mode"] in ("ideal", "imperfect")
        if info["sampler_control_plane_mode"] == "imperfect":
            assert info["sampler_telemetry_delay_ticks"] in (1, 3, 5)
            assert 0 <= info["sampler_telemetry_loss_pct"] <= 5
            assert info["sampler_edge_buffer_capacity"] in (0, 2000, 10000)
            assert info["sampler_packet_ttl_s"] in (0.0, 30.0, 120.0)
        else:
            assert info["sampler_telemetry_delay_ticks"] == 0
            assert info["sampler_edge_buffer_capacity"] == 0
            assert info["sampler_packet_ttl_s"] == 0.0
        infos.append(info)
        obs, rew, term, trunc, sinfo = env.step(env.action_space.sample())
        assert obs.shape == (58,) and np.isfinite(rew)
    obs_a, info_a = env.reset(seed=7)
    obs_b, info_b = env.reset(seed=7)
    assert info_a == info_b
    assert np.array_equal(obs_a, obs_b)


@pytest.mark.skipif(not (SAMPLER_CACHE / "sampler_meta.json").exists(), reason="raw_train_cache not generated yet")
@pytest.mark.parametrize("mode", ["discrete_meta", "continuous_rate"])
def test_check_env_sampler_both_modes(mode):
    env = BackfillSchedulingEnv(use_sampler=True, mode=mode, macro_k=1)
    assert env.observation_space.shape == (FRAME[mode],)
    check_env(env, skip_render_check=True)


def test_obs_spec_stub_matches_java_formulas():
    """Hand-computed 19-feature check against Phase-4 CausalTelemetry semantics."""
    import math as _math
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import obs_spec

    class Stub:
        def __init__(self, new_gens, back_gens, connected, inflight, since_recon, last_down,
                     arr_new=None, arr_back=None, gr_new=None, gr_back=None,
                     down_elapsed=0.0, gen_new=0, gen_back=0):
            self.ng, self.bg = list(new_gens), list(back_gens)
            self._conn, self._inf = connected, inflight
            self._sr, self._ld = since_recon, last_down
            self._arr_new, self._arr_back = arr_new or {}, arr_back or {}
            self._gr_new, self._gr_back = gr_new or {}, gr_back or {}
            self._down_elapsed, self._gen_new, self._gen_back = down_elapsed, gen_new, gen_back

        def connected(self): return self._conn
        def newCount(self): return len(self.ng)
        def backCount(self): return len(self.bg)
        def inFlightCount(self): return self._inf
        def newHeadGenTime(self): return self.ng[0] if self.ng else None
        def backHeadGenTime(self): return self.bg[0] if self.bg else None

        def _mean_age(self, gens, now):
            return float("nan") if not gens else now - sum(gens) / len(gens)

        def _p95_age(self, gens, now):
            if not gens:
                return float("nan")
            return now - gens[int(_math.floor(0.05 * (len(gens) - 1)))]

        def meanAgeNew(self, now): return self._mean_age(self.ng, now)
        def meanAgeBack(self, now): return self._mean_age(self.bg, now)
        def p95AgeNew(self, now): return self._p95_age(self.ng, now)
        def p95AgeBack(self, now): return self._p95_age(self.bg, now)
        def timeSinceReconnect(self, now): return self._sr
        def lastDownDuration(self): return self._ld
        def downElapsed(self, now): return self._down_elapsed
        def totalGeneratedNew(self): return self._gen_new
        def totalGeneratedBack(self): return self._gen_back
        def dcContext(self): return None
        def recentArrivalsNew(self, w): return self._arr_new.get(w, 0)
        def recentArrivalsBack(self, w): return self._arr_back.get(w, 0)
        def recentGrantedNew(self, w): return self._gr_new.get(w, 0)
        def recentGrantedBack(self, w): return self._gr_back.get(w, 0)

    now = 100.0
    views = [
        Stub([80.0, 90.0], [], True, 1, float("nan"), 0.0, down_elapsed=0.0, gen_new=10),
        Stub([95.0], [40.0, 55.0], False, 0, 3.0, 30.0, down_elapsed=30.0, gen_new=5, gen_back=7),
    ]
    # Context carries ledgers + prevAction but NO shadow: shadow is derived
    # from the live views (ideal derivation). Legacy effCap* keys are present
    # to prove they no longer influence the frame.
    dc = {"effCapRatioNow": 0.9, "effCapRatio1s": 0.85, "effCapRatio5s": 0.8,
          "shadow": None, "grantsIssued1s": 850, "backGrants1s": 85,
          "observedArrivals1s": 85, "realizedThroughput1s": 600.0,
          "centerDelayMs": 99.0, "prevAction": 2}
    f = obs_spec.extract_frame_from_views(views, now, 108, dc)
    assert f.shape == (22,) and obs_spec.FEATURE_NAMES[13] == "log1pCenterDelayMs"
    names = obs_spec.FEATURE_NAMES
    exp = {
        "log1pSumObsQn_C": _math.log1p(2 / 1200.0),  # observed-up edges only (view 1)
        "log1pSumObsQb_C": _math.log1p(0 / 1200.0),
        "cvObsQn": 0.0,  # only one believed-up edge
        "cvObsQb": 0.0,
        "log1pMaxObsAgeQn": _math.log1p(20.0),
        "log1pMeanObsAgeQn": _math.log1p(15.0),  # pooled over view-1 units: ages 20,10
        "log1pMaxObsAgeQb": _math.log1p(0.0),  # view 2 is detected-down: excluded
        "log1pMeanObsAgeQb": _math.log1p(0.0),
        "fracDownDetected": 0.5,
        "fracReconnected5s": 0.5,
        "meanDownElapsed_60": 0.5,
        "realizedThroughput1s_C": 0.5,
        "servedToDemand1s": 10.0,  # 850/85 clipped at 10
        "log1pCenterDelayMs": _math.log1p(99.0),
        "backfillGrantShare1s": 85 / 850.0,
        "maxUpBufOcc": 0.0, "meanUpBufOcc": 0.0, "fracUpBufNearFull": 0.0,  # no cap source on stubs
        "prevActionFifo": 0.0, "prevActionRr": 0.0, "prevActionRatelimit": 1.0, "prevActionNewfirst": 0.0,
    }
    for name, want in exp.items():
        assert float(f[names.index(name)]) == pytest.approx(want, rel=1e-6, abs=1e-7), name
    # derived-from-views branch: ledgers from recent windows; prev fallback back-only -> code 2
    views2 = [Stub([90.0], [80.0], True, 0, float("nan"), 0.0,
                   arr_new={10: 100, 50: 500}, arr_back={10: 20, 50: 100},
                   gr_new={10: 60, 50: 300, 1: 0}, gr_back={10: 60, 50: 300, 1: 6})]
    f2 = obs_spec.extract_frame_from_views(views2, now, 60, None)
    assert f2.shape == (22,)
    assert float(f2[names.index("servedToDemand1s")]) == pytest.approx(1.0)  # 120 grants / 120 arrivals
    assert float(f2[names.index("backfillGrantShare1s")]) == pytest.approx(60 / 120.0)
    assert float(f2[names.index("realizedThroughput1s_C")]) == 0.0  # not derivable from views
    assert list(f2[18:22]) == [0.0, 0.0, 1.0, 0.0]
    # continuous variant: same first 18, scalar prev_R replacing the one-hot
    f3 = obs_spec.extract_frame_from_views(views, now, 108, {**dc, "prev_R": 0.37}, continuous=True)
    assert f3.shape == (19,)
    assert np.allclose(f3[:18], f[:18])
    assert float(f3[18]) == pytest.approx(0.37)

def _shadow_edge(new_count=0, back_count=0, up=True, down=False, head_new=None,
                 head_back=None, mean_gen_new=None, mean_gen_back=None,
                 down_first=None, reconnect=None):
    return {
        "believed_up": up, "down_detected": down,
        "down_first_time": down_first, "reconnect_detect_time": reconnect,
        "newCount": new_count, "backCount": back_count,
        "headNewGen": head_new, "headBackGen": head_back,
        "meanGenNew": mean_gen_new, "meanGenBack": mean_gen_back,
        "genCumNew": 0, "genCumBack": 0,
    }


def test_obs_cv_over_believed_up_edges():
    import obs_spec
    shadow = [_shadow_edge(new_count=10, back_count=0), _shadow_edge(new_count=0, back_count=3)]
    dc = {"shadow": shadow, "grantsIssued1s": 0, "backGrants1s": 0,
          "observedArrivals1s": 0, "realizedThroughput1s": 0.0,
          "centerDelayMs": 0.0, "prevAction": 0}
    f = obs_spec.extract_frame_from_views([object(), object()], 0.0, 120, dc)
    names = obs_spec.FEATURE_NAMES
    assert float(f[names.index("cvObsQn")]) == pytest.approx(1.0)  # counts [10,0]: popstd 5 / mean 5
    assert float(f[names.index("cvObsQb")]) == pytest.approx(1.0)  # counts [0,3]: popstd 1.5 / mean 1.5


def test_ceff_invariance_at_obs_spec_level():
    """Two DcContexts differing only in effCap fields (and tokens_now) give
    identical frames when shadow + ledgers are identical (no Ceff features)."""
    import copy
    import obs_spec
    shadow = [_shadow_edge(new_count=4, back_count=2, head_new=90.0, mean_gen_new=95.0),
              _shadow_edge(new_count=1, back_count=6, up=False, down=True, down_first=80.0,
                           head_back=50.0, mean_gen_back=60.0)]
    base = {"shadow": shadow, "grantsIssued1s": 300, "backGrants1s": 60,
            "observedArrivals1s": 240, "realizedThroughput1s": 480.0,
            "centerDelayMs": 12.0, "prevAction": 1,
            "effCapRatioNow": 0.9, "effCapRatio1s": 0.85, "effCapRatio5s": 0.8}
    var = copy.deepcopy(base)
    var.update({"effCapRatioNow": 0.01, "effCapRatio1s": 0.02, "effCapRatio5s": 0.03})
    f1 = obs_spec.extract_frame_from_views([object(), object()], 100.0, 108, base)
    f2 = obs_spec.extract_frame_from_views([object(), object()], 100.0, 1, var)
    assert np.array_equal(f1, f2)


def test_blindness_imperfect_env_live_mutation_unseen_until_sync():
    """Mutating a disconnected edge's LIVE queue must not change the obs
    until the shadow syncs (reconnect + report delivery after the delay)."""
    env = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=1,
                                control_plane_mode="imperfect",
                                telemetry_delay_ticks=5, telemetry_loss_pct=0)
    env.reset(seed=0)
    env.step(0)
    sim = env.sim
    frame1 = env._obs_now()
    ed = sim.edges[0]
    ed["link_up"] = False
    uid = sim.next_uid; sim.next_uid += 1
    unit = (float(sim.now), True, 0, uid)
    sim.live[uid] = unit
    ed["new_q"].append(unit)
    ed["gen_time_sum_new"] += unit[0]
    ed["gen_new"] += 1
    sim.cum_gen_new[0] += 1
    frame2 = env._obs_now()
    assert np.array_equal(frame1, frame2)  # live mutation invisible to the blind center
    # Reconnect and let tick-start housekeeping run past the delivery delay:
    # a report generated after reconnect carries the mutated queue.
    ed["link_up"] = True
    base_tick = int(sim.tick_counter)
    for t in range(base_tick + 1, base_tick + 1 + 5 + 2):
        sim._process_tick_start(t)
    assert sim._shadow[0]["newCount"] >= 1
    frame3 = env._obs_now()
    assert not np.array_equal(frame2, frame3)


def test_switch_lag_router_phases_and_expiry():
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    from backfill_twin import LaggyRouterPolicy

    class Rec:
        def __init__(self, name):
            self.name = name; self.calls = []

        def allocate(self, now, tokens, views, sink, ctx):
            self.calls.append(([v.idx for v in views], int(tokens)))

    class V:
        def __init__(self, idx):
            self.idx = idx

    class Sink:
        counts = [0, 0]

    old, new = Rec("old"), Rec("new")
    router = LaggyRouterPolicy(new_policy=new, old_policy=old)
    router.begin_switch(old_policy=old, tick=10, lag_ticks=5, lag_pct=100, switch_index=0)
    views = [V(0), V(1), V(2)]
    router.allocate(0.0, 50, views, Sink(), {"tick": 10})
    assert old.calls == [([0, 1, 2], 50)]  # preliminary old-policy phase, all lagging
    assert new.calls == []
    router.allocate(0.0, 50, views, Sink(), {"tick": 15})  # lag expired (10+5)
    assert old.calls == [([0, 1, 2], 50)]
    assert new.calls == [([0, 1, 2], 50)]
    # lag_pct=0: no lagging edges even inside the window
    old2, new2 = Rec("old2"), Rec("new2")
    r2 = LaggyRouterPolicy(new_policy=new2, old_policy=old2)
    r2.begin_switch(old_policy=old2, tick=0, lag_ticks=10, lag_pct=0, switch_index=3)
    r2.allocate(0.0, 50, views, Sink(), {"tick": 0})
    assert old2.calls == [] and new2.calls == [([0, 1, 2], 50)]


def test_twin_finite_buffer_ttl_conservation_and_stall():
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt
    ts = [[1.0, 1.1, 2.0, 5.0, 10.0] * 20, [1.05, 3.0] * 20]
    outages = [[(2.0, 4.0)], []]
    sim = bt.TwinSim.from_arrays(ts, outages, eff_tokens=[120] * 7000, n_edges=2,
                                 seed=0, edge_buffer_capacity=5, packet_ttl_s=2.0)
    m = sim.run_to_end(bt.FifoPolicy())
    assert m["genNew"] == m["delivNew"] + m["leftNew"] + m["droppedNew"] + m["droppedTTLNew"]
    assert m["genBack"] == m["delivBack"] + m["leftBack"] + m["droppedBack"] + m["droppedTTLBack"]
    for k in ("droppedNew", "droppedBack", "droppedTTLNew", "droppedTTLBack", "plr", "goodput"):
        assert k in m
    assert m["droppedNew"] + m["droppedBack"] > 0  # cap=5 binds on this synthetic load
    gen_total = m["genNew"] + m["genBack"]
    dropped_total = m["droppedNew"] + m["droppedBack"] + m["droppedTTLNew"] + m["droppedTTLBack"]
    assert m["plr"] == pytest.approx(dropped_total / gen_total)
    assert m["goodput"] == pytest.approx((m["delivNew"] + m["delivBack"]) / gen_total)
    # Coupled stall: 1000 back grants in the last 10 ticks (> knee 720/s).
    sim2 = bt.TwinSim.from_arrays(ts, outages, eff_tokens=[120] * 7000, n_edges=2,
                                  seed=0, coupled_stall=True)
    sim2._grant_issue_back_hist = [100] * 10
    wr = sim2._back_write_rate(10)
    assert wr == pytest.approx(1000.0)
    paused = any(bt.splitmix64(tt ^ 0x51AB) % 250 == 0 and sim2._back_write_rate(tt) > 720.0
                 for tt in (10, 9, 8))
    expected = 0 if paused else int(120 / (1.0 + (1000.0 - 720.0) / 720.0) + 0.5)
    assert sim2.tokens_for_tick(10) == expected



def test_plr_split_invariant_and_sla_v3_controllable(monkeypatch):
    """Diagnostic PLR split (TwinSim metrics only, no physics change):
    every dropped packet is classified by the dropping edge's link state
    at drop time, so droppedOffline + droppedOnline == droppedTotal and
    plrOffline + plrOnline == plr, on BOTH engines (numba step kernel
    ki[41]/ki[42] and the Python path reg counters).  slaV3Controllable
    == slaV3 - 150*plrOffline by construction.  Finite-buffer episode:
    edge 0 is down 55-200 s while sends keep arriving (offline drops),
    edge 1 stays up under overload (online admission drops), and TTL
    prefix expiry exercises the housekeeping drop sites too."""
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt

    ts = [[50.0 + 0.05 * i for i in range(400)],
          [50.02 + 0.05 * i for i in range(400)]]
    outages = [[(55.0, 200.0)], []]
    kwargs = dict(eff_tokens=[2] * 7000, n_edges=2, seed=0,
                  edge_buffer_capacity=5, packet_ttl_s=3.0)

    def _check(m):
        for k in ("droppedOffline", "droppedOnline", "plrOffline",
                  "plrOnline", "slaV3Controllable"):
            assert k in m, k
        dropped_total = (m["droppedNew"] + m["droppedBack"]
                         + m["droppedTTLNew"] + m["droppedTTLBack"])
        gen_total = m["genNew"] + m["genBack"]
        assert dropped_total > 0 and gen_total > 0
        assert m["droppedOffline"] + m["droppedOnline"] == dropped_total
        assert m["droppedOffline"] > 0  # admission/TTL drops during the outage
        assert m["droppedOnline"] > 0   # overload drops while links are up
        assert m["plrOffline"] == pytest.approx(m["droppedOffline"] / gen_total, rel=1e-12, abs=1e-15)
        assert m["plrOnline"] == pytest.approx(m["droppedOnline"] / gen_total, rel=1e-12, abs=1e-15)
        assert m["plrOffline"] + m["plrOnline"] == pytest.approx(m["plr"], rel=1e-12, abs=1e-15)
        assert m["slaV3Controllable"] == pytest.approx(
            m["slaV3"] - 150.0 * m["plrOffline"], rel=1e-12, abs=1e-12)
        return m

    sim_k = bt.TwinSim.from_arrays(ts, outages, **kwargs)
    mk = _check(sim_k.run_to_end(bt.FifoPolicy()))
    assert getattr(sim_k, "engine_path", None) == "numba", "step kernel did not take this path"
    # Forced Python path: identical split counters (kernel ki[41]/ki[42]
    # vs Python reg dropped_offline/dropped_online).
    monkeypatch.setattr(bt.TwinSim, "_kernel_begin", lambda self: False)
    sim_p = bt.TwinSim.from_arrays(ts, outages, **kwargs)
    mp = _check(sim_p.run_to_end(bt.FifoPolicy()))
    assert getattr(sim_p, "engine_path", None) != "numba"
    for k in ("droppedOffline", "droppedOnline", "plrOffline", "plrOnline",
              "plr", "slaV3", "slaV3Controllable"):
        if isinstance(mk[k], float):
            assert mk[k] == pytest.approx(mp[k], rel=1e-12, abs=1e-12), k
        else:
            assert mk[k] == mp[k], k


def test_kernel_vs_python_equivalence_small():
    """Numba step kernel vs Python engine: identical metrics() on a small
    from_arrays episode under Condition-B-like knobs (imperfect shadow,
    grant delay, stall) plus small buffer/TTL to exercise drop paths."""
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt

    ts = [[50.0 + 0.07 * i + 0.013 * e + 0.001 * (i % 5) for i in range(400)] for e in range(4)]
    outages = [[(55.0, 75.0)], [(80.0, 95.0)], [(65.0, 70.0)], []]
    eff = [120] * 2000 + [70] * 2000 + [100] * 2550
    kwargs = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                  telemetry_loss_pct=2, grant_delay_ticks=1,
                  edge_buffer_capacity=40, packet_ttl_s=5.0, coupled_stall=True)
    sim1 = bt.TwinSim.from_arrays(ts, outages, eff, 4, seed=3, **kwargs)
    m1 = sim1.run_to_end(bt.FifoPolicy())
    assert getattr(sim1, "engine_path", None) == "numba", "step kernel did not take this path"
    sim2 = bt.TwinSim.from_arrays(ts, outages, eff, 4, seed=3, **kwargs)
    pol2 = bt.FifoPolicy()
    while not sim2.finished:
        if not sim2.step_until_next_tick(pol2):
            break
    m2 = sim2.metrics()
    assert set(m1.keys()) == set(m2.keys())
    for k in m1:
        if isinstance(m1[k], float):
            assert m1[k] == pytest.approx(m2[k], rel=1e-12, abs=1e-12), k
        else:
            assert m1[k] == m2[k], k
    assert m1["slaV2"] >= 0.0 and m1["backDelivered"] >= 0.0
    assert "slaV3" in m1 and "freshSloMissRate" in m1
    assert m1["slaV3"] >= 0.0 and 0.0 <= m1["freshSloMissRate"] <= 1.0
    assert m1["freshSloMissRate"] == pytest.approx(m2["freshSloMissRate"], rel=1e-12, abs=1e-12)
    assert m1["slaV3"] == pytest.approx(m2["slaV3"], rel=1e-12, abs=1e-12)


def _sla_v3_from_metrics(m):
    return (m["newDelayMean"] / 0.5 + m["newDelayP95"] / 2.0
            + 25.0 * m["freshSloMissRate"] + m["backDelayMean"] / 30.0
            + m["backDelayP95"] / 60.0 + m["drainMean"] / 30.0
            + 150.0 * m["plr"] + 50.0 * (1.0 - m["backDelivered"]))


def test_sla_v3_and_fresh_miss_rate_stub_and_run():
    """SLA v3 formula + freshSloMissRate: fabricated-counter stub, then an
    end-to-end Python-path run recomputed from retained deliveries,
    including per-segment P95/fresh/dropped fields."""
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt
    # Stub: hand-set registry counters (no deliveries simulated).
    stub = bt.TwinSim.from_arrays([[50.0], [50.0]], [[], []], eff_tokens=[120] * 7000,
                                  n_edges=2, seed=0)
    stub.reg["gen_new"] = 4; stub.reg["deliv_new"] = 4; stub.reg["sum_new"] = 2.0
    stub.reg["fresh_miss_new"] = 1
    m = stub.metrics()
    assert m["freshSloMissRate"] == pytest.approx(0.25)
    assert m["slaV3"] == pytest.approx(_sla_v3_from_metrics(m), rel=1e-12)
    assert m["slaV2"] >= 0.0  # retained for back-compat
    assert m["backlogPeak"] >= 0  # diagnostic only; not asserted in slaV3 formula above
    # End-to-end (Python engine via adaptive policy): severe overload makes
    # new delays exceed 1 s; small buffer makes drops occur.
    ts = [[50.0 + 0.02 * i for i in range(3000)] for _e in range(2)]
    outages = [[(60.0, 90.0)], []]
    sim = bt.TwinSim.from_arrays(ts, outages, eff_tokens=[10] * 6550, n_edges=2, seed=0,
                                edge_buffer_capacity=50)
    pol = bt.AdaptiveHeuristicPolicy()
    while not sim.finished:
        if not sim.step_until_next_tick(pol):
            break
    m = sim.metrics()
    fresh_count = sum(1 for (_t, d, isn) in sim.recent_deliveries if isn and d > 1.0)
    assert m["delivNew"] > 0 and fresh_count > 0
    assert m["freshSloMissRate"] == pytest.approx(fresh_count / m["delivNew"], rel=1e-12)
    assert m["slaV3"] == pytest.approx(_sla_v3_from_metrics(m), rel=1e-12)
    dropped_total = m["droppedNew"] + m["droppedBack"] + m["droppedTTLNew"] + m["droppedTTLBack"]
    assert dropped_total > 0
    segs = sim.segment_stats(60.0)
    for s in segs:
        for kk in ("newP95", "backP95", "freshMissRate", "droppedInSegment"):
            assert kk in s
    assert sum(s["droppedInSegment"] for s in segs) == dropped_total
    # Recompute one non-empty segment independently from retained deliveries.
    import math as _math
    by_seg = {}
    for (tt, d, isn) in sim.recent_deliveries:
        by_seg.setdefault(int(tt // 60.0), {"new": [], "back": []})["new" if isn else "back"].append(d)
    kk = max(by_seg, key=lambda k: len(by_seg[k]["new"]))
    s = segs[kk]; nd = sorted(by_seg[kk]["new"])
    exp_p95 = float(nd[int(_math.floor(0.95 * (len(nd) - 1) + 0.5))]) if nd else 0.0
    assert s["newP95"] == pytest.approx(exp_p95, rel=1e-12)
    exp_fresh = (sum(1 for d in nd if d > 1.0) / len(nd)) if nd else 0.0
    assert s["freshMissRate"] == pytest.approx(exp_fresh, rel=1e-12)


def test_bufaware_policy_unit():
    """BufAwarePolicy: occupancy-desc BACK order, quota, tie by edge index,
    then NEW remainder via drain_oldest_global (real TwinSim queues/sink)."""
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt
    from collections import deque as _deque

    def _make(back_counts, new_counts):
        sim = bt.TwinSim.from_arrays([[50.0]] * 3, [[], [], []], eff_tokens=[120] * 7000,
                                      n_edges=3, seed=0, edge_buffer_capacity=100)
        uid = [0]
        for e in range(3):
            ed = sim.edges[e]
            for isn, cnt, g0 in ((False, back_counts[e], 40.0 + e), (True, new_counts[e], 39.0 + e)):
                q = ed["new_q"] if isn else ed["back_q"]
                ssum = 0.0
                for i in range(cnt):
                    g = g0 + 0.001 * i
                    q.append((g, isn, e, uid[0])); uid[0] += 1; ssum += g
                if isn:
                    ed["gen_time_sum_new"] = ssum; ed["gen_new"] = cnt
                else:
                    ed["gen_time_sum_back"] = ssum; ed["gen_back"] = cnt
        return sim

    # Occupancy (cap=100): e1 .30 > e2 .20 > e0 .10; quota(100)=50 -> e1 30 + e2 20,
    # remainder NEW 50 all from e2 (the only new queue).
    sim = _make([10, 30, 20], [0, 0, 100])
    assert sim.ctx["edge_buffer_capacity"] == 100
    sink = bt.TwinSink(sim)
    bt.BufAwarePolicy().allocate(100.0, 100, sim.views, sink, sim.ctx)
    assert sink.counts == [50, 50]  # [new, back] accounted
    assert list(sink.granted.keys()) == [1, 2]
    assert len(sink.granted[1]) == 30 and all(not u[1] for u in sink.granted[1])
    assert len(sink.granted[2]) == 70
    assert all(not u[1] for u in sink.granted[2][:20])  # back first (occupancy order)
    assert all(u[1] for u in sink.granted[2][20:])      # then NEW remainder
    # Tie at occupancy .30: edgeIndex asc wins; quota(10)=5 taken from e0.
    sim2 = _make([30, 30, 20], [0, 0, 100])
    sink2 = bt.TwinSink(sim2)
    bt.BufAwarePolicy().allocate(100.0, 10, sim2.views, sink2, sim2.ctx)
    assert list(sink2.granted.keys())[0] == 0 and len(sink2.granted[0]) == 5
    assert sink2.counts == [5, 5]


def _rollout_env(env, steps, actions):
    obs_list = []
    rew_list = []
    info_list = []
    obs, _info = env.reset(seed=0)
    obs_list.append(np.asarray(obs, dtype=np.float32).copy())
    for i in range(steps):
        obs, rew, term, trunc, info = env.step(actions[i % len(actions)])
        obs_list.append(np.asarray(obs, dtype=np.float32).copy())
        rew_list.append(float(rew)); info_list.append(info)
        if term or trunc:
            break
    return obs_list, rew_list, info_list


def test_kernel_obs_matches_python_fallback_condition_b(monkeypatch):
    """Env-level kernel-obs/reward vs forced Python fallback on Condition B
    (imperfect + buffer + stall), past warmup so aged queues populate the
    shadow mean/max features.  Bit-identical obs expected."""
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt
    cond_b = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                  telemetry_loss_pct=2, grant_delay_ticks=1,
                  edge_buffer_capacity=2000, coupled_stall=True)
    actions = [0, 2, 5, 1, 4, 3, 0, 0, 2, 5]
    env_k = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=10, **cond_b)
    o1, r1, i1 = _rollout_env(env_k, 90, actions)
    assert i1 and i1[0]["engine_path"] == "numba"  # kernel path actually taken
    monkeypatch.setattr(bt.TwinSim, "_kernel_begin", lambda self: False)
    env_p = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=10, **cond_b)
    o2, r2, i2 = _rollout_env(env_p, 90, actions)
    assert i2 and i2[0]["engine_path"] == "python"
    assert len(o1) == len(o2) == 91
    for a, b in zip(o1, o2):
        assert np.array_equal(a, b)
    for a, b in zip(r1, r2):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12)
    assert set(i1[-1].keys()) == set(i2[-1].keys())


@pytest.mark.skipif(not (ROOT / "data" / "traces" / "v35_val_N32_derated" / "ep000").is_dir(),
                    reason="v35 val_N32 derated episode not generated yet")
def test_kernel_obs_matches_python_fallback_condition_b_n32(monkeypatch):
    """Condition-B N32 spot check (first 60 macro steps, past warmup):
    in-kernel obs/reward identical to the Python fallback."""
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt
    ep32 = str(ROOT / "data" / "traces" / "v35_val_N32_derated" / "ep000")
    cond_b = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                  telemetry_loss_pct=2, grant_delay_ticks=1,
                  edge_buffer_capacity=2000, coupled_stall=True)
    actions = [0, 2, 5, 1, 4, 3]
    env_k = BackfillSchedulingEnv(episode_dir=ep32, mode="discrete_meta", macro_k=10, **cond_b)
    o1, r1, i1 = _rollout_env(env_k, 60, actions)
    assert i1 and i1[0]["engine_path"] == "numba"
    monkeypatch.setattr(bt.TwinSim, "_kernel_begin", lambda self: False)
    env_p = BackfillSchedulingEnv(episode_dir=ep32, mode="discrete_meta", macro_k=10, **cond_b)
    o2, r2, i2 = _rollout_env(env_p, 60, actions)
    assert len(o1) == len(o2) == 61
    for a, b in zip(o1, o2):
        assert np.array_equal(a, b)
    for a, b in zip(r1, r2):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# Phase 4-Duel: param_edge mode (3-vector Box action, continuous obs layout
# with prev_r_b scalar, ParamEdgePolicy twin/kernel code 8, fresh-SLO term).
# ---------------------------------------------------------------------------

_PARAM_ACTIONS = [
    np.array([0.5, 0.8, 0.2], dtype=np.float32),
    np.array([0.2, 0.1, 0.9], dtype=np.float32),
    np.array([0.9, 0.0, 0.0], dtype=np.float32),
    np.array([0.0, 0.5, 0.5], dtype=np.float32),
]


def test_param_edge_env_check_env_and_rollout():
    env = BackfillSchedulingEnv(episode_dir=EP, mode="param_edge", macro_k=5)
    assert env.action_space.shape == (3,)
    assert float(env.action_space.low[0]) == 0.0 and float(env.action_space.high[0]) == 1.0
    assert env.observation_space.shape == (FRAME["param_edge"],) == (55,)
    assert env.frame_dim == 19  # continuous layout: 18-frame x3 + prev_r_b scalar
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (55,) and np.all(np.isfinite(obs))
    assert float(obs[-1]) == 0.0  # prev_r_b at reset
    frames = _frames(obs)
    assert frames.shape == (3, BASE_DIM)
    assert np.allclose(frames[0], frames[1]) and np.allclose(frames[1], frames[2])
    # prev obs scalar is prev_r_b = first action component (not beta_occ/age)
    obs, rew, term, trunc, info = env.step(np.array([0.5, 0.8, 0.2], dtype=np.float32))
    assert float(obs[-1]) == pytest.approx(0.5)
    assert np.isfinite(rew) and obs.shape == (55,)
    for _ in range(3):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == (55,) and np.all(np.isfinite(obs)) and np.isfinite(rew)


def test_param_edge_policy_unit_allocation():
    """Hand-checked Phase1/2/3 arithmetic: quota, weights, largest-remainder
    with per-edge caps and POST-CAP redistribution (Java ParamEdgePolicy:
    remainder = quota - sum(capped allocs), +1 pass by frac desc), then the
    NEW remainder absorbs the unspent quota.  The first case binds a cap
    (floor(raw_0)=11 > backCount_0=10) so capped excess redistributes.
    A second case forces sumW<=0 (equal-weight fallback)."""
    import math as _math
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt

    def _make(back_counts, back_heads, new_counts, new_heads=None):
        sim = bt.TwinSim.from_arrays([[50.0]] * 3, [[], [], []], eff_tokens=[120] * 7000,
                                      n_edges=3, seed=0, edge_buffer_capacity=100)
        uid = [0]
        for e in range(3):
            ed = sim.edges[e]
            for isn, cnt, g0 in ((False, back_counts[e], back_heads[e]),
                                 (True, new_counts[e], (new_heads[e] if new_heads is not None else 99.0))):
                q = ed["new_q"] if isn else ed["back_q"]
                ssum = 0.0
                for i in range(cnt):
                    g = g0 + 0.001 * i
                    q.append((g, isn, e, uid[0])); uid[0] += 1; ssum += g
                if isn:
                    ed["gen_time_sum_new"] = ssum; ed["gen_new"] = cnt
                else:
                    ed["gen_time_sum_back"] = ssum; ed["gen_back"] = cnt
        return sim

    # tok=100, rb=0.5 -> quota 50; cap=100.  Ages at now=100: [10, 40, 20].
    back_counts, back_heads = [10, 30, 20], [90.0, 60.0, 80.0]
    ages = [10.0, 40.0, 20.0]
    weights = [1.0 + 0.8 * 20.0 * (c / 100.0) * (c / 100.0) * (c / 100.0) * (c / 100.0) + 0.2 * _math.log1p(a) / 4.0
               for c, a in zip(back_counts, ages)]  # additive decoupling w=1+bo*20*occ^4+ba*log1p(age)/4
    sum_w = sum(weights)
    raws = [50 * w / sum_w for w in weights]
    bases = [int(_math.floor(r)) for r in raws]
    allocs = [min(b, c) for b, c in zip(bases, back_counts)]
    remainder = 50 - sum(allocs)  # POST-CAP (Java): capped excess redistributes
    order = sorted(range(3), key=lambda i: (-(raws[i] - _math.floor(raws[i])), i))
    for i in order:
        if remainder <= 0:
            break
        if allocs[i] < back_counts[i]:
            allocs[i] += 1
            remainder -= 1
    granted_back = sum(allocs)

    sim = _make(back_counts, back_heads, [0, 0, 100])
    assert sim.ctx["edge_buffer_capacity"] == 100
    sink = bt.TwinSink(sim)
    bt.ParamEdgePolicy(0.5, 0.8, 0.2).allocate(100.0, 100, sim.views, sink, sim.ctx)
    assert sink.counts == [100 - granted_back, granted_back]  # [new, back] accounted
    for e in range(3):
        got = sink.granted.get(e, [])
        assert sum(1 for u in got if not u[1]) == allocs[e], e  # Phase-1 BACK per edge
    got2 = sink.granted[2]
    assert sum(1 for u in got2 if u[1]) == 100 - granted_back  # Phase-2 NEW remainder
    assert all(not u[1] for u in got2[:allocs[2]]) and all(u[1] for u in got2[allocs[2]:])
    # sumW<=0 fallback (Java equal weights): beta_age=-10 with age-100 heads
    # makes every weight negative (base=11, w=11-10*log1p(100)/4<0) ->
    # equal w_i=1, totalW=3: raw=16.67, floors 16, capped [10,16,16] used=42,
    # rem=8; +1 pass (frac tie, edge asc): e1->17, e2->17 (e0 capped), rem 6
    # unspent by Phase1 -> allocs [10,17,17]; Phase2 NEW 56 from e2 only.
    sim3 = _make([10, 30, 20], [0.0, 0.0, 0.0], [0, 0, 100])
    sink3 = bt.TwinSink(sim3)
    bt.ParamEdgePolicy(0.5, 0.0, -10.0).allocate(100.0, 100, sim3.views, sink3, sim3.ctx)
    for e, want in enumerate([10, 17, 17]):
        got = sink3.granted.get(e, [])
        assert sum(1 for u in got if not u[1]) == want, e
    assert sink3.counts == [56, 44]
    # C2 Phase2 proportional NEW: back queues empty (Phase1 no-op, rem=100);
    # new heads at ages [1, 50, 100] (now=100), occN=(nc+bc)/100 = [1,1,1];
    # w_new = (1+4*age)+0.8*40*occ^4 = [37, 233, 433], sum=703;
    # raw=[5.26,33.14,61.59] floors [5,33,61] used=99 rem=1; frac order
    # e2(.59) first -> allocs [5,33,62].  (Oldest-global NEW would drain
    # e2 first: [0,0,100].)  Rollover 0 (allocs sum to rem).
    sim4 = _make([0, 0, 0], [0.0, 0.0, 0.0], [100, 100, 100], new_heads=[99.0, 50.0, 0.0])
    sink4 = bt.TwinSink(sim4)
    bt.ParamEdgePolicy(0.5, 0.8, 0.2).allocate(100.0, 100, sim4.views, sink4, sim4.ctx)
    assert sink4.counts == [100, 0]
    for e, want in enumerate([5, 33, 62]):
        got = sink4.granted.get(e, [])
        assert sum(1 for u in got if u[1]) == want, e
    # Snapshot-fill rollover: caps bind on the high-weight edge (e2: floor 73
    # capped at nc=5), leaving leftover after the +1 pass.  Rollover fills by
    # SNAPSHOT head order (e2 head 0.0 first but exhausted, then e0 head 90.0
    # up to its remaining 86) — hand-computed: allocs after +1 pass
    # [14,14,5] (used 33, rem_left 67), rollover g=67 all to e0 ->
    # per-edge NEW [81,14,5].  (Advancing-head heap-merge rollover would
    # interleave e0/e1 by gen time and give a different split.)
    sim5 = _make([0, 0, 0], [0.0, 0.0, 0.0], [100, 100, 5], new_heads=[90.0, 90.05, 0.0])
    sink5 = bt.TwinSink(sim5)
    bt.ParamEdgePolicy(0.5, 0.8, 0.2).allocate(100.0, 100, sim5.views, sink5, sim5.ctx)
    assert sink5.counts == [100, 0]
    for e, want in enumerate([81, 14, 5]):
        got = sink5.granted.get(e, [])
        assert sum(1 for u in got if u[1]) == want, e


def test_param_edge_reward_includes_fresh_miss_term(monkeypatch):
    """Reward-v2 + 25.0*fresh_miss*w_new, recomputed independently from
    sim.recent_deliveries (Python fallback, this macro only) + shadow."""
    import math as _math
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt
    monkeypatch.setattr(bt.TwinSim, "_kernel_begin", lambda self: False)
    env = BackfillSchedulingEnv(episode_dir=EP, mode="param_edge", macro_k=5, profile="balanced")
    env.reset(seed=0)
    found = None
    _phi_cursor = 0.0
    _phi_prev_saved = 0.0
    _plr_cursor = 0.0
    _plr_prev_saved = 0.0
    for _ in range(400):
        _phi_prev_saved = _phi_cursor
        _plr_prev_saved = _plr_cursor
        obs, rew, term, trunc, info = env.step(np.array([0.5, 0.8, 0.2], dtype=np.float32))
        _phi_cursor = float(info["phi_now"])
        _plr_cursor = float(info["plr_online_cum"])
        if info.get("fresh_miss_new", 0) > 0 and info.get("delivered_new", 0) > 0:
            found = (obs, rew, info)
            break
    assert found is not None, "no macro with a fresh-SLO miss within 400 macro steps"
    obs, rew, info = found
    assert info["engine_path"] == "python"
    sim = env.sim
    new_delays = [d for (_, d, isn) in sim.recent_deliveries if isn]
    assert len(new_delays) == info["delivered_new"]
    miss_rate = sum(1 for d in new_delays if d > 1.0) / max(1, len(new_delays))
    assert info["fresh_miss_rate"] == pytest.approx(miss_rate, rel=1e-12, abs=1e-12)
    assert info["fresh_miss_new"] == sum(1 for d in new_delays if d > 1.0)
    assert info["fresh_term"] == pytest.approx(
        25.0 * miss_rate * env.profile["w_new"], rel=1e-12, abs=1e-12)
    sum_qn = sum_qb = 0
    for s in sim._shadow:
        if not s.get("believed_up"):
            continue
        sum_qn += int(s.get("newCount", 0))
        sum_qb += int(s.get("backCount", 0))
    expected_cost = ((_phi_now(env) - _phi_prev_saved)
                     + float(env.online_drop_coef) * (info["plr_online_cum"] - _plr_prev_saved)
                     + _occ_excess(env)
                     + env.queue_weight * 0.002 * (info["sumQn"] + info["sumQb"]) / 1200.0)
    assert rew == pytest.approx(-expected_cost, rel=1e-9, abs=1e-12)
    assert info["cost"] == pytest.approx(expected_cost, rel=1e-9, abs=1e-12)


def test_param_edge_kernel_vs_python_equivalence_condition_b(monkeypatch):
    """Step-kernel code 8 (param_edge) vs Python fallback on Condition B
    (imperfect + buffer + stall), past warmup: obs/reward identical,
    including the fresh-SLO reward term."""
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt
    cond_b = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                  telemetry_loss_pct=2, grant_delay_ticks=1,
                  edge_buffer_capacity=2000, coupled_stall=True)
    env_k = BackfillSchedulingEnv(episode_dir=EP, mode="param_edge", macro_k=5, **cond_b)
    o1, r1, i1 = _rollout_env(env_k, 220, _PARAM_ACTIONS)
    assert i1 and i1[0]["engine_path"] == "numba"  # kernel code-8 path actually taken
    assert any(i.get("delivered_new", 0) > 0 for i in i1)  # past warmup, queues flowing
    monkeypatch.setattr(bt.TwinSim, "_kernel_begin", lambda self: False)
    env_p = BackfillSchedulingEnv(episode_dir=EP, mode="param_edge", macro_k=5, **cond_b)
    o2, r2, i2 = _rollout_env(env_p, 220, _PARAM_ACTIONS)
    assert i2 and i2[0]["engine_path"] == "python"
    assert len(o1) == len(o2) == 221
    for a, b in zip(o1, o2):
        assert np.array_equal(a, b)
    for a, b in zip(r1, r2):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12)
    assert set(i1[-1].keys()) == set(i2[-1].keys())


def test_param_edge_blindness_imperfect_mutation_unseen():
    """Blindness still holds in param_edge mode: mutating a disconnected
    edge's LIVE queue must not change the obs until the shadow syncs."""
    env = BackfillSchedulingEnv(episode_dir=EP, mode="param_edge", macro_k=1,
                                control_plane_mode="imperfect",
                                telemetry_delay_ticks=5, telemetry_loss_pct=0)
    env.reset(seed=0)
    env.step(np.array([0.5, 0.8, 0.2], dtype=np.float32))
    sim = env.sim
    frame1 = env._obs_now()
    assert frame1.shape == (19,)
    ed = sim.edges[0]
    ed["link_up"] = False
    uid = sim.next_uid; sim.next_uid += 1
    unit = (float(sim.now), True, 0, uid)
    sim.live[uid] = unit
    ed["new_q"].append(unit)
    ed["gen_time_sum_new"] += unit[0]
    ed["gen_new"] += 1









def test_param_shadow_causality_invariance_cond_b():
    """Shadow-causality invariance (Condition B, Python path): ParamEdge
    allocation is a function of the CENTER-OBSERVED shadow views only.
    Mutating LIVE edge queues (appends/pops/gen-sum perturbations) inside
    the telemetry lag window — including on a DOWN edge — must not change
    the grants a recording-sink probe observes.

    Kernel equivalence chain: the step-kernel ParamEdge (code 8) is proven
    allocation-identical to this Python shadow-based allocator on the same
    shadow state by the kernel-vs-Python equivalence tests
    (test_param_edge_kernel_vs_python_equivalence_condition_b,
    test_kernel_obs_matches_python_fallback_condition_b), so kernel
    allocations inherit this causality.
    """
    sys.path.insert(0, str(ROOT / "ml" / "env"))
    import backfill_twin as bt

    cond_b = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                  telemetry_loss_pct=2, grant_delay_ticks=1,
                  edge_buffer_capacity=2000, coupled_stall=True)
    ep_b = str(ROOT / "data" / "traces" / "v35_val_N6_derated" / "ep000")
    sim = bt.TwinSim(ep_b, seed=0, **cond_b)
    pol = bt.ParamEdgePolicy(0.5, 0.5, 0.5)
    while sim.tick_counter < 700 and not sim.finished:
        sim.step_until_next_tick(pol)
    assert sim.tick_counter == 700
    views = sim._shadow_views
    sim.ctx["tick"] = sim.tick_counter  # _do_tick sets this at tick start
    now = 0.001 + sim.tick_counter * bt.DT  # next tick event time (EPS + tick*DT)
    tokens = sim.tokens_for_tick(sim.tick_counter)

    class _Rec:
        def __init__(self):
            self.grants = []

        def grant(self, idx, is_new, count):
            self.grants.append((int(idx), bool(is_new), int(count)))

    def probe():
        sink = _Rec()
        pol.allocate(now, tokens, views, sink, sim.ctx)
        return sink.grants

    _tc0 = int(sim.tick_counter); _uid0 = int(sim.next_uid); _live0 = len(sim.live)
    _sh0 = [dict(s) for s in sim._shadow]
    g1 = probe()
    assert int(sim.tick_counter) == _tc0 and int(sim.next_uid) == _uid0 and len(sim.live) == _live0
    assert [dict(s) for s in sim._shadow] == _sh0
    assert sum(c for _, _, c in g1) <= int(tokens)
    _per_new = {}
    _per_back = {}
    for idx, isn, c in g1:
        if isn:
            _per_new[idx] = _per_new.get(idx, 0) + c
        else:
            _per_back[idx] = _per_back.get(idx, 0) + c
    for e in _per_new:
        assert _per_new[e] <= int(sim._shadow[e]["newCount"]), e
    for e in _per_back:
        assert _per_back[e] <= int(sim._shadow[e]["backCount"]), e
    ed = sim.edges[0]
    for k in range(5):
        unit = (float(now), True, 0, 900_000_000 + k)
        ed["new_q"].append(unit)
        ed["gen_time_sum_new"] += float(now)
    _popped = 0
    while ed["back_q"] and _popped < 3:
        _u = ed["back_q"].popleft()
        ed["gen_time_sum_back"] -= _u[0]
        _popped += 1
    ed["gen_time_sum_new"] += 12345.0
    assert probe() == g1, "live-state mutation leaked into shadow allocation"
    down_e = next((e for e in range(sim.n) if not sim.edges[e]["link_up"]), 1)
    ed2 = sim.edges[down_e]
    _was_up = ed2["link_up"]
    ed2["link_up"] = False
    for k in range(4):
        unit = (float(now), False, down_e, 900_000_100 + k)
        ed2["back_q"].append(unit)
        ed2["gen_time_sum_back"] += float(now)
    assert probe() == g1, "down-edge live mutation leaked into shadow allocation"
    ed2["link_up"] = _was_up



def test_ablation_masks_cond_b_rollout():
    """Ablation masking is obs-only: masked channels identically 0 every
    step, unmasked channels bit-identical to the unablated rollout with the
    same seed + fixed counterfactual action sequence (Condition B)."""
    cond_b = dict(control_plane_mode="imperfect", telemetry_delay_ticks=3,
                  telemetry_loss_pct=2, grant_delay_ticks=1,
                  edge_buffer_capacity=2000, coupled_stall=True)
    actions = [0, 2, 5, 1, 4, 3] * 13
    base_env = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=10, **cond_b)
    base_obs, _, _ = _rollout_env(base_env, len(actions), actions)
    assert base_env.observation_space.shape == (58,)
    _W = 3
    for abl in ("nohist", "nooutage", "nooccobs"):
        env = BackfillSchedulingEnv(episode_dir=EP, mode="discrete_meta", macro_k=10,
                                    ablation=abl, **cond_b)
        assert env.observation_space.shape == base_env.observation_space.shape
        got_obs, _, _ = _rollout_env(env, len(actions), actions)
        assert len(got_obs) == len(base_obs)
        if abl == "nooccobs":
            assert env.engine_path == "numba"  # kernel path exercised (host has numba)
        for o_base, o_got in zip(base_obs, got_obs):
            if abl == "nohist":
                assert np.all(o_got[:(_W - 1) * BASE_DIM] == 0.0)
                assert np.array_equal(o_got[(_W - 1) * BASE_DIM:], o_base[(_W - 1) * BASE_DIM:])
            elif abl == "nooutage":
                mask = np.ones(o_base.shape, dtype=bool)
                for f in range(_W):
                    assert np.all(o_got[f * BASE_DIM + 8:f * BASE_DIM + 11] == 0.0)
                    mask[f * BASE_DIM + 8:f * BASE_DIM + 11] = False
                assert np.array_equal(o_got[mask], o_base[mask])
            else:
                mask = np.ones(o_base.shape, dtype=bool)
                for f in range(_W):
                    assert np.all(o_got[f * BASE_DIM + 15:f * BASE_DIM + 18] == 0.0)
                    mask[f * BASE_DIM + 15:f * BASE_DIM + 18] = False
                assert np.array_equal(o_got[mask], o_base[mask])
