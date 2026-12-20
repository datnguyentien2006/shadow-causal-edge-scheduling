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

from shadownet_v2 import ShadowNetV2ActorCritic, GRU_H, NODE_H, G_DIM, LOCAL_DIM, Z_CTX_DIM

SCHEMA_VERSION = "shadownet_v2.0"


def _tolist(t):
    return t.detach().cpu().numpy().astype(np.float64).tolist()


def _canonical_sha(doc_weights):
    payload = json.dumps(doc_weights, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def export_to_json(model: ShadowNetV2ActorCritic, path, metadata=None):
    sd = model.state_dict()
    doc = {
        "schema_version": SCHEMA_VERSION,
        "dims": {"g_dim": G_DIM, "local_dim": LOCAL_DIM, "z_ctx_dim": Z_CTX_DIM,
                 "node_input_dim": LOCAL_DIM + Z_CTX_DIM, "gru_hidden": GRU_H, "node_hidden": NODE_H,
                 "delta_out": 2},
        "obs_clip": [-10.0, 10.0],
        "action_bounds": {"rb": [0.0, 0.85], "delta_n": [-2.0, 2.0], "delta_b": [-2.0, 2.0]},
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
        G = self.gru
        r = self._sigmoid(g @ G["W_ir"].T + G["b_ir"] + h_prev @ G["W_hr"].T + G["b_hr"])
        z = self._sigmoid(g @ G["W_iz"].T + G["b_iz"] + h_prev @ G["W_hz"].T + G["b_hz"])
        n = np.tanh(g @ G["W_in"].T + G["b_in"] + r * (h_prev @ G["W_hn"].T + G["b_hn"]))
        h = (1.0 - z) * n + z * h_prev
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
        return {"h": h, "delta_rb": delta_rb[:, 0], "rb": rb[:, 0], "z_ctx": z_ctx,
                "delta_n": delta_n, "delta_b": delta_b}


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

