"""Deterministic per-environment RNG utilities (Numba @njit).

Design: state is an explicit uint64 scalar; njit cannot mutate scalar
arguments by reference, so every function takes the state and RETURNS the
new state together with the value(s). No global RNG is ever used inside
prange(E) - each environment owns rng_state[e].
"""
import numpy as np
from numba import njit

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
M1 = np.uint64(0xBF58476D1CE4E5B9)
M2 = np.uint64(0x94D049BB133111EB)


@njit(cache=True)
def splitmix64(state):
    """One splitmix64 step: returns (new_state, output_u64)."""
    state = state + GOLDEN
    z = state
    z = (z ^ (z >> np.uint64(30))) * M1
    z = (z ^ (z >> np.uint64(27))) * M2
    z = z ^ (z >> np.uint64(31))
    return state, z


@njit(cache=True)
def xorshift64star(state):
    """xorshift64* step: returns (new_state, output_u64). State must be nonzero."""
    x = state
    x = x ^ (x >> np.uint64(12))
    x = x ^ (x << np.uint64(25))
    x = x ^ (x >> np.uint64(27))
    return x, x * np.uint64(2685821657736338717)


@njit(cache=True)
def rng_uniform(state):
    """Uniform [0,1): returns (new_state, float)."""
    state, z = xorshift64star(state)
    return state, (z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def rng_normal(state):
    """Standard normal via Box-Muller (one draw per call): returns (new_state, float)."""
    state, u1 = rng_uniform(state)
    state, u2 = rng_uniform(state)
    u1 = max(u1, 1e-12)
    return state, np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


@njit(cache=True)
def rng_poisson(state, lam):
    """Knuth Poisson for small lambda; normal approximation above 30 (documented)."""
    lam = max(lam, 0.0)
    if lam <= 0.0:
        return state, 0
    if lam > 30.0:
        state, z = rng_normal(state)
        return state, int(max(0.0, np.floor(lam + np.sqrt(lam) * z + 0.5)))
    L = np.exp(-lam)
    k = 0
    p = 1.0
    while True:
        state, u = rng_uniform(state)
        p *= u
        if p <= L:
            return state, k
        k += 1


@njit(cache=True)
def rng_pareto(state, alpha, scale=1.0):
    """Pareto(alpha) heavy tail: returns (new_state, float)."""
    state, u = rng_uniform(state)
    u = min(max(u, 1e-12), 1.0 - 1e-12)
    return state, scale * (u ** (-1.0 / alpha) - 1.0)
