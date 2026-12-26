"""ShadowNet-V2 JSON export/import + zero-dependency NumPy reference forward.

Contract: v2/contracts/CONTRACT.md and shadownet_v2_schema.json.
Torch Linear layout [out,in]; forward y = x @ W.T + b.
The NumPy reference uses float64 accumulations (documented: torch reference is
float32, expected diff ~1e-7..1e-6 < the 1e-6 contract gate on 50-step sequences).
"""
import hashlib
import json

import numpy as np
import torch

from rb_base import (BASE_POLICY, C_NOM_RB, LOG1P_8000, rb_base_components,  # noqa: F401
                     rb_base_np)
from shadownet_v2 import (RESID_SCALE, ShadowNetV2ActorCritic, GRU_H, NODE_H,  # noqa: F401
                          G_DIM, LOCAL_DIM, Z_CTX_DIM)

SCHEMA_VERSION = "shadownet_v2.0"


def _tolist(t):
    return t.detach().cpu().numpy().astype(np.float64).tolist()


def _canonical_sha(doc_weights):
    payload = json.dumps(doc_weights, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def export_to_json(model: ShadowNetV2ActorCritic, path, metadata=None):
    sd = model.state_dict()
    # Wave2: torch actor uses RESID_SCALE=1.0 (shadownet_v2), not the frozen
    # rb_base BASE_POLICY value 0.45. The NumPy twin reads resid_scale from bp
    # (rsc below), so override ONLY in the exported doc to keep parity exact
    # for non-zero head_rb. Legacy docs (0.45) still load with legacy scale.
    _bp_doc = dict(BASE_POLICY)
    _bp_doc["resid_scale"] = float(RESID_SCALE)
    doc = {
        "schema_version": SCHEMA_VERSION,
        "dims": {"g_dim": G_DIM, "local_dim": LOCAL_DIM, "z_ctx_dim": Z_CTX_DIM,
                 "node_input_dim": LOCAL_DIM + Z_CTX_DIM, "gru_hidden": GRU_H, "node_hidden": NODE_H,
                 "delta_out": 2},
        "obs_clip": [-10.0, 10.0],
        "action_bounds": {"rb": [0.0, 0.45], "delta_n": [-2.0, 2.0], "delta_b": [-2.0, 2.0]},
        "base_policy": _bp_doc,
        "base_c2": {"rb": 0.2, "beta_occ": 0.0, "beta_age": 0.75},
        "weights_layout": "torch Linear [out,in]; forward y = x @ W.T + b",
        "gru_gate_order": ["r", "z", "n"],
        "activation": "tanh",
        "gru": {
            "W_ir": _tolist(sd["gru.weight_ih"][:GRU_H]), "b_ir": _tolist(sd["gru.bias_ih"][:GRU_H]),
            "W_hr": _tolist(sd["gru.weight_hh"][:GRU_H]), "b_hr": _tolist(sd["gru.bias_hh"][:GRU_H]),
            "W_iz": _tolist(sd["gru.weight_ih"][GRU_H:2 * GRU_H]), "b_iz": _tolist(sd["gru.bias_ih"][GRU_H:2 * GRU_H]),
            "W_hz": _tolist(sd["gru.weight_hh"][GRU_H:2 * GRU_H]), "b_hz": _tolist(sd["gru.bias_hh"][GRU_H:2 * GRU_H]),
            "W_in": _tolist(sd["gru.weight_ih"][2 * GRU_H:]), "b_in": _tolist(sd["gru.bias_ih"][2 * GRU_H:]),
            "W_hn": _tolist(sd["gru.weight_hh"][2 * GRU_H:]), "b_hn": _tolist(sd["gru.bias_hh"][2 * GRU_H:]),
        },
        "head_rb": {"W": _tolist(sd["head_rb.weight"]), "b": _tolist(sd["head_rb.bias"])},
        "head_ctx": {"W": _tolist(sd["head_ctx.weight"]), "b": _tolist(sd["head_ctx.bias"])},
        "node_mlp": {"W1": _tolist(sd["node_mlp.0.weight"]), "b1": _tolist(sd["node_mlp.0.bias"]),
                      "W2": _tolist(sd["node_mlp.2.weight"]), "b2": _tolist(sd["node_mlp.2.bias"])},
        "metadata": metadata or {"created": "", "source": "v2/models/json_codec.py export_to_json"},
    }
    doc["sha256_self"] = _canonical_sha({k: doc[k] for k in ("gru", "head_rb", "head_ctx", "node_mlp")})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return doc


def validate_schema(doc):
    req = ["schema_version", "dims", "obs_clip", "action_bounds", "base_c2", "weights_layout",
           "gru", "head_rb", "head_ctx", "node_mlp", "sha256_self", "metadata"]
    for k in req:
        assert k in doc, f"missing key {k}"
    assert doc["schema_version"] == SCHEMA_VERSION
    gru = doc["gru"]
    for k in ["W_ir", "b_ir", "W_hr", "b_hr", "W_iz", "b_iz", "W_hz", "b_hz", "W_in", "b_in", "W_hn", "b_hn"]:
        assert k in gru, f"missing gru.{k}"
    assert np.asarray(gru["W_ir"]).shape == (GRU_H, G_DIM)
    assert np.asarray(gru["W_hr"]).shape == (GRU_H, GRU_H)
    assert np.asarray(doc["head_ctx"]["W"]).shape == (Z_CTX_DIM, GRU_H)
    assert np.asarray(doc["node_mlp"]["W1"]).shape == (NODE_H, LOCAL_DIM + Z_CTX_DIM)
    assert np.asarray(doc["node_mlp"]["W2"]).shape == (2, NODE_H)
    expected = _canonical_sha({k: doc[k] for k in ("gru", "head_rb", "head_ctx", "node_mlp")})
    assert doc["sha256_self"] == expected, "sha256_self mismatch"
    # V2.1: base_policy is present in new exports; legacy JSON without it keeps
    # Fixed-C2 semantics (rb = clip(0.2 + delta_rb, 0, 0.85)). sha256_self
    # stays weights-only either way.
    if "base_policy" in doc:
        bp = doc["base_policy"]
        for k in ("kind", "ratio_threshold", "g14_threshold", "rb_lo", "rb_slope",
                  "resid_scale", "rb_min", "rb_max"):
            assert k in bp, f"missing base_policy.{k}"
        assert bp["kind"] == "rule_proactive_queue_v1"
        assert list(doc["action_bounds"]["rb"]) == [0.0, 0.45]
    return True


class ShadowNetV2Numpy:
    """Pure-NumPy reference forward simulating exact Pure-Java math (float64)."""

    def __init__(self, doc):
        validate_schema(doc)
        self.d = doc
        self.gru = {k: np.asarray(v, dtype=np.float64) for k, v in doc["gru"].items()}
        self.head_rb = {k: np.asarray(v, dtype=np.float64) for k, v in doc["head_rb"].items()}
        self.head_ctx = {k: np.asarray(v, dtype=np.float64) for k, v in doc["head_ctx"].items()}
        self.node_mlp = {k: np.asarray(v, dtype=np.float64) for k, v in doc["node_mlp"].items()}
        self.base_policy = doc.get("base_policy")  # None => legacy Fixed-C2
        # Constant weight layouts for the latency-sensitive single-step path.
        # Every product is the same float64 sum as the per-gate reference form
        # (checked by the parity tests); fusing removes ~10 tiny NumPy ops per
        # step, which dominate at N=6..32.
        G = self.gru

        def _c(a):
            return np.ascontiguousarray(a, dtype=np.float64)

        self._W_rz = _c(np.vstack([np.hstack([G["W_ir"].T, G["W_iz"].T]),
                                   np.hstack([G["W_hr"].T, G["W_hz"].T])]))
        self._b_rz = _c(np.concatenate([G["b_ir"] + G["b_hr"], G["b_iz"] + G["b_hz"]]))
        self._W_in = _c(G["W_in"].T)
        self._b_in = _c(G["b_in"])
        self._W_hn = _c(G["W_hn"].T)
        self._b_hn = _c(G["b_hn"])
        # head_ctx (12) and head_rb (1) share the same input h.
        self._W_h = _c(np.hstack([self.head_ctx["W"].T, self.head_rb["W"].T]))
        self._b_h = _c(np.concatenate([self.head_ctx["b"], self.head_rb["b"]]))
        # node_mlp input is [x_local (10) | z_ctx (12)]; apply the two blocks
        # separately so z_ctx needs no per-node repeat/materialised concat.
        W1 = self.node_mlp["W1"]
        self._W1x = _c(W1[:, :LOCAL_DIM].T)
        self._W1z = _c(W1[:, LOCAL_DIM:].T)
        self._b1 = _c(self.node_mlp["b1"])
        self._W2 = _c(self.node_mlp["W2"].T)
        self._b2 = _c(self.node_mlp["b2"])

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def forward(self, g, x_local, node_mask, h_prev):
        g = np.asarray(g, dtype=np.float64)
        x_local = np.asarray(x_local, dtype=np.float64)
        node_mask = np.asarray(node_mask, dtype=np.float64)
        h_prev = np.asarray(h_prev, dtype=np.float64)
        g = np.clip(g, -10.0, 10.0)
        x_local = np.clip(x_local, -10.0, 10.0)
        if self.base_policy is None:
            # Legacy Fixed-C2 semantics (unchanged reference form).
            G = self.gru
            r = self._sigmoid(g @ G["W_ir"].T + G["b_ir"] + h_prev @ G["W_hr"].T + G["b_hr"])
            z = self._sigmoid(g @ G["W_iz"].T + G["b_iz"] + h_prev @ G["W_hz"].T + G["b_hz"])
            n = np.tanh(g @ G["W_in"].T + G["b_in"] + r * (h_prev @ G["W_hn"].T + G["b_hn"]))
            h = (1.0 - z) * n + z * h_prev
            rb_base = np.zeros(g.shape[0], dtype=np.float64)
            resid_rb = 0.65 * np.tanh(h @ self.head_rb["W"].T + self.head_rb["b"])[:, 0]
            delta_rb = 0.65 * np.tanh(h @ self.head_rb["W"].T + self.head_rb["b"])
            rb = np.clip(0.20 + delta_rb, 0.0, 0.85)
            z_ctx = np.tanh(h @ self.head_ctx["W"].T + self.head_ctx["b"])
            Bn, Nn, _ = x_local.shape
            xz = np.concatenate([x_local, np.repeat(z_ctx[:, None, :], Nn, axis=1)], axis=2)
            hidden = np.tanh(xz @ self.node_mlp["W1"].T + self.node_mlp["b1"])
            raw = hidden @ self.node_mlp["W2"].T + self.node_mlp["b2"]
            delta = 2.0 * np.tanh(raw)
            delta_n = delta[..., 0] * node_mask
            delta_b = delta[..., 1] * node_mask
            return {"h": h, "delta_rb": delta_rb[:, 0], "resid_rb": resid_rb,
                    "rb": rb[:, 0] if rb.ndim > 1 else rb, "rb_base": rb_base, "z_ctx": z_ctx,
                    "delta_n": delta_n, "delta_b": delta_b}
        # V2.1: rb_base first, then learned residual (zero-dependency twin
        # of the torch actor in shadownet_v2.py).
        bp = self.base_policy
        rth = float(bp["ratio_threshold"])
        g14t = float(bp["g14_threshold"])
        rlo = float(bp["rb_lo"])
        rsl = float(bp["rb_slope"])
        rmin = float(bp["rb_min"])
        rmax = float(bp["rb_max"])
        rsc = float(bp["resid_scale"])
        if g.shape[0] == 1:
            # Single-step path (online inference / eval): 1-D vectors cut the
            # per-step NumPy dispatch count roughly in half.
            g0 = g[0]
            x0 = x_local[0]
            m0 = node_mask[0]
            hp = h_prev[0]
            o = np.concatenate((g0, hp)) @ self._W_rz + self._b_rz
            s = 1.0 / (1.0 + np.exp(-o))
            r = s[:GRU_H]
            z = s[GRU_H:]
            n = np.tanh(g0 @ self._W_in + self._b_in + r * (hp @ self._W_hn + self._b_hn))
            h0 = n + z * (hp - n)
            oh = h0 @ self._W_h + self._b_h
            zc = np.tanh(oh[:Z_CTX_DIM])
            resid = rsc * float(np.tanh(oh[Z_CTX_DIM]))
            qb = float(np.expm1(x0[:, 1]) @ m0) * C_NOM_RB
            if g0[10] > 1e-6:
                bcap = float(np.expm1(min(max(g0[10], 0.0), 1.0) * LOG1P_8000))
                ratio = qb / bcap if bcap > 1.0 else qb
            else:
                ratio = 0.0
            rbb = (rlo + rsl * min(1.0, ratio)) if (ratio > rth or g0[14] > g14t) else 0.0
            rb = min(max(rbb + resid, rmin), rmax)
            hidden = np.tanh(x0 @ self._W1x + zc @ self._W1z + self._b1)
            raw = hidden @ self._W2 + self._b2
            d = (np.tanh(raw) * 2.0) * m0[:, None]
            return {"h": h0[None], "delta_rb": np.array([rb - 0.20]), "resid_rb": np.array([resid]),
                    "rb": np.array([rb]), "rb_base": np.array([rbb]), "z_ctx": zc[None],
                    "delta_n": d[None, :, 0], "delta_b": d[None, :, 1]}
        gh = np.concatenate((g, h_prev), axis=1)
        o = gh @ self._W_rz + self._b_rz
        s = 1.0 / (1.0 + np.exp(-o[:, :2 * GRU_H]))
        r = s[:, :GRU_H]
        z = s[:, GRU_H:]
        n = np.tanh(g @ self._W_in + self._b_in + r * (h_prev @ self._W_hn + self._b_hn))
        h = n + z * (h_prev - n)
        oh = h @ self._W_h + self._b_h
        z_ctx = np.tanh(oh[:, :Z_CTX_DIM])
        qb = (C_NOM_RB * np.expm1(x_local[..., 1]) * node_mask).sum(1)
        bcap = np.expm1(np.clip(g[:, 10], 0.0, 1.0) * LOG1P_8000)
        ratio = np.where(g[:, 10] > 1e-6, qb / np.maximum(bcap, 1.0), 0.0)
        active = (ratio > rth) | (g[:, 14] > g14t)
        rb_base = np.where(active, rlo + rsl * np.minimum(1.0, ratio), 0.0)
        resid_rb = rsc * np.tanh(oh[:, Z_CTX_DIM])
        rb = np.clip(rb_base + resid_rb, rmin, rmax)
        delta_rb = rb - 0.20
        hidden = np.tanh(x_local @ self._W1x + (z_ctx @ self._W1z)[:, None, :] + self._b1)
        raw = hidden @ self._W2 + self._b2
        delta = 2.0 * np.tanh(raw)
        delta_n = delta[..., 0] * node_mask
        delta_b = delta[..., 1] * node_mask
        return {"h": h, "delta_rb": delta_rb, "resid_rb": resid_rb, "rb": rb,
                "rb_base": rb_base, "z_ctx": z_ctx, "delta_n": delta_n, "delta_b": delta_b}


def load_from_json(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return ShadowNetV2Numpy(doc), doc


if __name__ == "__main__":
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "v2" / "models"))
    torch.manual_seed(7)
    model = ShadowNetV2ActorCritic().eval()
    # randomize all params (non-identity) for a genuine parity test
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    doc = export_to_json(model, str(root / "v2" / "models" / "_smoke_shadownet.json"))
    ref, _ = load_from_json(str(root / "v2" / "models" / "_smoke_shadownet.json"))
    B, N = 2, 6
    maxdiff = 0.0
    h_t = torch.zeros(B, GRU_H)
    hn = np.zeros((B, GRU_H))
    for step in range(10):
        g = torch.randn(B, G_DIM)
        x = torch.randn(B, N, LOCAL_DIM)
        mask = torch.ones(B, N); mask[0, 4:] = 0
        with torch.no_grad():
            out = model(g, x, mask, h_t)
        h_t = out["h"]
        res = ref.forward(g.numpy(), x.numpy(), mask.numpy(), hn)
        hn = res["h"]
        for k in ("h", "delta_rb", "delta_n", "delta_b"):
            a = out[k].numpy().astype(np.float64)
            maxdiff = max(maxdiff, float(np.max(np.abs(a - res[k]))))
    print("10-step torch-vs-numpy max_abs_diff = %.3e" % maxdiff)
    assert maxdiff < 1e-6, maxdiff
    print("JSON PARITY TEST PASS")

