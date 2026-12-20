"""Verify downloaded zero-GPU canary output.

Checks that canary_receipt.json, metrics.csv and best_joint_model.json exist and
are non-empty, and that the downloaded best_joint_model.json passes
ShadowNetV2Numpy <-> PyTorch parity < 1e-6 over 50 recurrent sequences.

Run: python v2/tests/verify_canary_output.py [--dir v2/reports/kaggle_canary_output]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "models"))

from json_codec import load_from_json  # noqa: E402
from shadownet_v2 import ShadowNetV2ActorCritic, GRU_H  # noqa: E402


def find(dirpath, name):
    hits = sorted(Path(dirpath).rglob(name))
    return hits[0] if hits else None


def torch_from_doc(doc):
    import torch
    m = ShadowNetV2ActorCritic()
    sd = m.state_dict()
    g = doc["gru"]

    def t(x):
        return torch.tensor(np.asarray(x), dtype=torch.float32)

    sd["gru.weight_ih"] = torch.cat([t(g["W_ir"]), t(g["W_iz"]), t(g["W_in"])], 0)
    sd["gru.bias_ih"] = torch.cat([t(g["b_ir"]), t(g["b_iz"]), t(g["b_in"])], 0)
    sd["gru.weight_hh"] = torch.cat([t(g["W_hr"]), t(g["W_hz"]), t(g["W_hn"])], 0)
    sd["gru.bias_hh"] = torch.cat([t(g["b_hr"]), t(g["b_hz"]), t(g["b_hn"])], 0)
    sd["head_rb.weight"] = t(doc["head_rb"]["W"]); sd["head_rb.bias"] = t(doc["head_rb"]["b"])
    sd["head_ctx.weight"] = t(doc["head_ctx"]["W"]); sd["head_ctx.bias"] = t(doc["head_ctx"]["b"])
    sd["node_mlp.0.weight"] = t(doc["node_mlp"]["W1"]); sd["node_mlp.0.bias"] = t(doc["node_mlp"]["b1"])
    sd["node_mlp.2.weight"] = t(doc["node_mlp"]["W2"]); sd["node_mlp.2.bias"] = t(doc["node_mlp"]["b2"])
    m.load_state_dict(sd)
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="v2/reports/kaggle_canary_output")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    base = ROOT / a.dir
    rec_p = find(base, "canary_receipt.json")
    met_p = find(base, "metrics.csv")
    mod_p = find(base, "best_joint_model.json")
    assert rec_p and rec_p.stat().st_size > 0, "canary_receipt.json missing/empty"
    assert met_p and met_p.stat().st_size > 0, "metrics.csv missing/empty"
    assert mod_p and mod_p.stat().st_size > 0, "best_joint_model.json missing/empty"
    rec = json.loads(rec_p.read_text())
    ref, doc = load_from_json(str(mod_p))
    model = torch_from_doc(doc)
    torch.manual_seed(3)
    maxdiff = 0.0
    h_t = torch.zeros(2, GRU_H)
    hn = np.zeros((2, GRU_H))
    for _ in range(50):
        g = torch.randn(2, 18)
        x = torch.randn(2, 9, 10)
        mask = torch.ones(2, 9)
        mask[0, 5:] = 0
        with torch.no_grad():
            out = model(g, x, mask, h_t)
        h_t = out["h"]
        res = ref.forward(g.numpy(), x.numpy(), mask.numpy(), hn)
        hn = res["h"]
        for k in ("h", "delta_rb", "delta_n", "delta_b"):
            maxdiff = max(maxdiff, float(np.max(np.abs(out[k].numpy().astype(np.float64) - res[k]))))
    res = {"receipt": str(rec_p.relative_to(ROOT)), "metrics": str(met_p.relative_to(ROOT)),
           "model": str(mod_p.relative_to(ROOT)),
           "receipt_status": rec.get("status"), "receipt_commit": rec.get("commit"),
           "timing": rec.get("timing"), "median_kl": rec.get("median_kl"),
           "mean_clipfrac": rec.get("mean_clipfrac"), "resumed_step": rec.get("resumed_step"),
           "json_vs_torch_max_abs_diff": maxdiff, "parity_target": 1e-6,
           "status": "PASS" if maxdiff < 1e-6 and rec.get("status") == "PASS" else "FAIL"}
    out = ROOT / "v2" / "reports" / "canary_output_verification.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if res["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
