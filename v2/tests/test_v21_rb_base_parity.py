"""V2.1 Pillar 2: rb_base_np vs audit reference, JSON parity, param count.

- rb_base_np equals the audit reference recomputed from ground-truth
  env.sh_qb / env.b_cap / g14 on randomized obs, including
  ratio = 0.35 +/- eps, g14 = 0.001 +/- eps and b_cap in {0,1,6,2000,8000},
  to < 1e-9.
- JSON torch-vs-NumPy parity < 1e-6 (10-step recurrence, randomized params).
- Exported (JSON) parameter count == 6023 (critic_node is training-only).

Run: python v2/tests/test_v21_rb_base_parity.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "models"))

from rb_base import rb_base_np  # noqa: E402


def _audit_reference(qb_total, b_cap, g14):
    """Independent recomputation from ground-truth qb/b_cap/g14 (audit formula)."""
    finite = b_cap > 0
    ratio = (qb_total / max(b_cap, 1.0)) if finite else 0.0
    active = (ratio > 0.35) or (g14 > 0.001)
    return (0.15 + 0.20 * min(1.0, ratio)) if active else 0.0


def _make_case(rng, b_cap, qb_total, g14, N=6, mask=None):
    """Random per-node qb_i summing to qb_total; build (g, x, mask) obs."""
    if mask is None:
        mask = (rng.random(N) > 0.25).astype(np.float64)
        if mask.sum() == 0:
            mask[0] = 1.0
    w = rng.random(N) + 0.05
    w = w * mask
    qb_i = qb_total * w / w.sum()
    x = np.zeros((1, N, 10))
    x[0, :, 1] = np.log1p(qb_i / 1200.0)          # hat_Qb_norm (realistic >= 0)
    g = np.zeros((1, 18))
    g[0, 10] = np.log1p(b_cap) / np.log1p(8000.0) if b_cap > 0 else 0.0
    g[0, 14] = g14
    return g, x, mask, float(qb_i.sum())


def test_rb_base_audit_reference():
    rng = np.random.default_rng(1234)
    max_diff = 0.0
    cases = []
    for b_cap in (0.0, 1.0, 6.0, 2000.0, 8000.0):
        for ratio_target in (0.0, 0.35 - 1e-6, 0.35 + 1e-6, 0.8, 2.5):
            for g14 in (0.0, 0.001 - 1e-9, 0.001, 0.001 + 1e-9, 0.05):
                qb_total = ratio_target * b_cap if b_cap > 0 else rng.random() * 5000.0
                if b_cap == 0:
                    qb_total = rng.random() * 5000.0
                cases.append((b_cap, qb_total, g14))
    for _ in range(300):
        b_cap = float(rng.choice([0.0, 1.0, 6.0, 2000.0, 8000.0]))
        qb_total = float(rng.random() * 9000.0)
        g14 = float(rng.random() * 0.02)
        cases.append((b_cap, qb_total, g14))
    for b_cap, qb_total, g14 in cases:
        g, x, mask, qb_sum = _make_case(rng, b_cap, qb_total, g14)
        got = float(rb_base_np(g, x, mask)[0])
        exp = _audit_reference(qb_sum, b_cap, g14)
        # rb_base reconstructs bcap from g[10]; allow only float roundoff.
        max_diff = max(max_diff, abs(got - exp))
        assert abs(got - exp) < 1e-9, (b_cap, qb_total, g14, got, exp)
    print(f"audit-reference cases={len(cases)} max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-9


def _count_json_params(doc):
    def _n(o):
        if isinstance(o, list):
            return sum(_n(v) for v in o)
        if isinstance(o, dict):
            return sum(_n(v) for v in o.values())
        return 1
    return sum(_n(doc[k]) for k in ("gru", "head_rb", "head_ctx", "node_mlp"))


def test_json_parity_and_count():
    from json_codec import export_to_json, load_from_json
    from shadownet_v2 import ShadowNetV2ActorCritic
    torch.manual_seed(7)
    model = ShadowNetV2ActorCritic().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    with tempfile.TemporaryDirectory() as td:
        path = str(Path(td) / "model.json")
        doc = export_to_json(model, path)
        n_params = _count_json_params(doc)
        assert doc["base_policy"]["kind"] == "rule_proactive_queue_v1"
        assert doc["action_bounds"]["rb"] == [0.0, 0.45]
        ref, _ = load_from_json(path)
        B, N = 2, 6
        maxdiff = 0.0
        h_t = torch.zeros(B, 32)
        hn = np.zeros((B, 32))
        rng = np.random.default_rng(3)
        for _step in range(10):
            g = torch.tensor(rng.normal(0, 0.7, (B, 18)), dtype=torch.float32)
            g[:, 10] = torch.tensor(rng.random(B), dtype=torch.float32)
            g[:, 14] = torch.tensor(rng.random(B) * 0.01, dtype=torch.float32)
            x = torch.tensor(rng.normal(0, 0.7, (B, N, 10)), dtype=torch.float32)
            x[..., 1] = torch.tensor(np.abs(rng.normal(0, 1.0, (B, N))), dtype=torch.float32)
            mask = torch.ones(B, N); mask[0, 4:] = 0
            with torch.no_grad():
                out = model(g, x, mask, h_t)
            h_t = out["h"]
            res = ref.forward(g.numpy().astype(np.float64), x.numpy().astype(np.float64),
                              mask.numpy().astype(np.float64), hn)
            hn = res["h"]
            for k in ("h", "delta_rb", "resid_rb", "rb", "rb_base", "delta_n", "delta_b"):
                a = out[k].numpy().astype(np.float64)
                maxdiff = max(maxdiff, float(np.max(np.abs(a - res[k]))))
    print(f"exported_params={n_params} torch-vs-numpy max_abs_diff={maxdiff:.3e}")
    assert n_params == 6023, n_params
    assert maxdiff < 1e-6, maxdiff


def test_legacy_json_fixed_c2():
    """Legacy JSON without base_policy keeps Fixed-C2 rb=clip(0.2+delta,0,0.85)."""
    from json_codec import ShadowNetV2Numpy, export_to_json
    from shadownet_v2 import ShadowNetV2ActorCritic
    import copy
    torch.manual_seed(9)
    model = ShadowNetV2ActorCritic().eval()
    with tempfile.TemporaryDirectory() as td:
        doc = export_to_json(model, str(Path(td) / "m.json"))
    legacy = copy.deepcopy(doc)
    legacy.pop("base_policy", None)
    legacy["action_bounds"]["rb"] = [0.0, 0.85]
    ref = ShadowNetV2Numpy(legacy)
    B, N = 2, 4
    rng = np.random.default_rng(5)
    g = rng.normal(0, 0.5, (B, 18)); x = rng.normal(0, 0.5, (B, N, 10))
    mask = np.ones((B, N)); h = np.zeros((B, 32))
    out = ref.forward(g, x, mask, h)
    with torch.no_grad():
        raw = 0.65 * torch.tanh(model.head_rb(torch.tensor(out["h"], dtype=torch.float32))).numpy()[:, 0]
    assert np.allclose(out["delta_rb"], raw, atol=1e-12), (out["delta_rb"], raw)
    assert np.allclose(out["rb"], np.clip(0.20 + raw, 0.0, 0.85), atol=1e-12)
    print("legacy Fixed-C2 semantics preserved")


if __name__ == "__main__":
    test_rb_base_audit_reference()
    test_json_parity_and_count()
    test_legacy_json_fixed_c2()
    print("PASS test_v21_rb_base_parity (3 tests)")
