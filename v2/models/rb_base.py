"""Rule-Proactive-Queue residual base (V2.1 Pillar 2), pure NumPy reference.

No torch import: this module is the zero-dependency specification shared by
the exported JSON NumPy forward (json_codec.py) and the parity tests. The
torch twin lives inside ShadowNetV2ActorCritic (shadownet_v2.py) and must
match these semantics exactly.

Formula (frozen for V2.1):
    qb_i   = 1200.0 * expm1(clip(x[...,1], -10, 10)) * mask
    qb     = qb_i.sum(1)
    bcap   = expm1(clip(g[:,10], 0, 1) * log1p(8000.0))   # 0 iff g10 == 0
    finite = g[:,10] > 1e-6
    ratio  = where(finite, qb / maximum(bcap, 1.0), 0.0)
    active = (ratio > 0.35) | (g[:,14] > 0.001)
    rb_base = where(active, 0.15 + 0.20*minimum(1.0, ratio), 0.0)

1200.0 (C_NOM) is a fixed feature-scale constant (log1p(q/C_NOM) inverse),
not a capacity claim. g[:,10] == 0 marks an unbounded buffer (B_cap == 0),
for which occupancy/ratio are undefined and rb_base stays 0 unless the
causal loss proxy g[:,14] fires.
"""
import numpy as np

C_NOM_RB = 1200.0
LOG1P_8000 = float(np.log1p(8000.0))

BASE_POLICY = {
    "kind": "rule_proactive_queue_v1",
    "ratio_threshold": 0.35,
    "g14_threshold": 0.001,
    "rb_lo": 0.15,
    "rb_slope": 0.20,
    "resid_scale": 0.45,
    "rb_min": 0.0,
    "rb_max": 0.45,
}


def rb_base_components(g, x, mask, ratio_threshold=0.35, g14_threshold=0.001,
                       rb_lo=0.15, rb_slope=0.20):
    """Return (rb_base, ratio, qb, bcap) for batched causal observations.

    g: (B, 18); x: (B, N, 10); mask: (B, N). All float64 computation.
    """
    g = np.asarray(g, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    qb_i = C_NOM_RB * np.expm1(np.clip(x[..., 1], -10.0, 10.0)) * mask
    qb = qb_i.sum(1)
    g10 = np.clip(g[:, 10], 0.0, 1.0)
    bcap = np.expm1(g10 * LOG1P_8000)
    finite = g[:, 10] > 1e-6
    ratio = np.where(finite, qb / np.maximum(bcap, 1.0), 0.0)
    active = (ratio > ratio_threshold) | (g[:, 14] > g14_threshold)
    rb_base = np.where(active, rb_lo + rb_slope * np.minimum(1.0, ratio), 0.0)
    return rb_base, ratio, qb, bcap


def rb_base_np(g, x, mask, **kwargs):
    """Rule-Proactive-Queue base action r_b^base in [0, 0.35] (exact formula)."""
    rb_base, _ratio, _qb, _bcap = rb_base_components(g, x, mask, **kwargs)
    return rb_base
