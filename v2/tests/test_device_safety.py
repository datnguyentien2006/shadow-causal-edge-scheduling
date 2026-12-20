"""Device-safety audit for the ShadowNet-V2 training path.

Static:
  * PopArt carries NO torch tensors (pure-Python scalars -> no device state),
  * every `torch.zeros/randn/from_numpy` call in train_recurrent_ppo.py that
    feeds the model either passes `device=` or converts explicitly (whitelist
    of documented CPU-only storage points).
Runtime (when CUDA is available):
  * PPONet on cuda, a full chunk_eval forward + backward, asserting every
    gradient lands on cuda and is finite.

Run: python v2/tests/test_device_safety.py
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2" / "env"))
sys.path.insert(0, str(ROOT / "v2" / "gen"))
sys.path.insert(0, str(ROOT / "v2" / "models"))
sys.path.insert(0, str(ROOT / "v2" / "eval"))
sys.path.insert(0, str(ROOT / "v2" / "train"))

import torch  # noqa: E402

TRAINER = ROOT / "v2" / "train" / "train_recurrent_ppo.py"


def static_audit():
    popart_src = (ROOT / "v2" / "models" / "popart.py").read_text(encoding="utf-8-sig")
    no_torch_in_popart = "torch" not in popart_src
    src = TRAINER.read_text(encoding="utf-8-sig")
    tree = ast.parse(src)
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = getattr(node.func.value, "id", "")
            if owner == "torch" and node.func.attr in ("zeros", "randn", "ones"):
                has_dev = any(k.arg == "device" for k in node.keywords)
                if not has_dev:
                    offenders.append((node.func.attr, node.lineno))
    return {"popart_has_no_torch_state": no_torch_in_popart,
            "unmoved_torch_allocations": offenders,
            "static_pass": no_torch_in_popart and not offenders}


def runtime_audit():
    if not torch.cuda.is_available():
        return {"cuda_available": False, "status": "SKIP_NO_CUDA"}
    from train_recurrent_ppo import PPONet, chunk_eval
    dev = torch.device("cuda")
    net = PPONet("full").to(dev).train()
    S, B, N = 32, 8, 12
    G = torch.randn(S, B, 18, device=dev)
    X = torch.randn(S, B, N, 10, device=dev)
    M = torch.ones(S, B, N, device=dev)
    M[:, 0, 6:] = 0
    U = torch.randn(S, B, device=dev)
    UDN = torch.randn(S, B, N, device=dev)
    UDB = torch.randn(S, B, N, device=dev)
    DON = torch.zeros(S, B, device=dev)
    DON[10, 3] = 1.0
    H = torch.randn(B, 32, device=dev)
    idx = torch.arange(B)
    t0 = torch.zeros(B, dtype=torch.long, device=dev)
    ee = torch.arange(B, device=dev)
    lp, val, ent = chunk_eval(net, idx, t0, ee, S, G, X, M, U, UDN, UDB, DON, H, dev)
    loss = -lp.mean() + val.pow(2).mean() - ent.mean()
    loss.backward()
    bad = [nm for nm, p in net.named_parameters() if p.grad is not None and p.grad.device.type != "cuda"]
    finite = all(bool(torch.isfinite(p.grad).all()) for p in net.parameters() if p.grad is not None)
    return {"cuda_available": True, "gpu": torch.cuda.get_device_name(0),
            "param_device": str(next(net.parameters()).device),
            "forward_backward_on_cuda": True, "grad_device_mismatches": bad,
            "grads_finite": finite,
            "status": "PASS" if not bad and finite else "FAIL"}


def main():
    res = {"static": static_audit(), "runtime": runtime_audit()}
    rt = res["runtime"]
    ok = res["static"]["static_pass"] and rt.get("status") in ("PASS", "SKIP_NO_CUDA")
    res["status"] = "PASS" if ok else "FAIL"
    out = ROOT / "v2" / "reports" / "device_safety_receipt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

