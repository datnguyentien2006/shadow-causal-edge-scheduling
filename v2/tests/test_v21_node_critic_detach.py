"""V2.1 Pillar 3: critic_node detachment (zero critic->actor leakage).

- Backward on v_node.sum() gives None/zero grads for actor trunk params
  (gru, head_rb, head_ctx, node_mlp) while critic_node itself trains.
- Node pi-loss (factored lp_node) gives None/zero grads for ALL critic
  params (critic, critic_gru, critic_node).

Run: python v2/tests/test_v21_node_critic_detach.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train"):
    sys.path.insert(0, str(ROOT / p))

from shadownet_v2 import ShadowNetV2ActorCritic  # noqa: E402


def _is_zero_grad(module):
    return all(p.grad is None or float(p.grad.abs().max()) == 0.0
               for p in module.parameters())


def _nonzero_grad(module):
    return any(p.grad is not None and float(p.grad.abs().max()) > 0.0
               for p in module.parameters())


def test_node_critic_detach():
    torch.manual_seed(11)
    actor = ShadowNetV2ActorCritic()
    B, N = 3, 7
    g = torch.randn(B, 18); g[:, 10] = torch.rand(B); g[:, 14] = torch.rand(B) * 0.01
    x = torch.randn(B, N, 10); x[..., 1] = x[..., 1].abs()
    mask = torch.ones(B, N); mask[2, 5:] = 0
    h0 = torch.zeros(B, 32)

    out = actor(g, x, mask, h0)
    assert out["v_node"].shape == (B, N)
    out["v_node"].sum().backward()
    for name in ("gru", "head_rb", "head_ctx", "node_mlp"):
        mod = getattr(actor, name)
        assert _is_zero_grad(mod), f"v_node leaked gradient into actor.{name}"
    assert _nonzero_grad(actor.critic_node), "critic_node received no gradient (sanity)"
    print("v_node.sum() backward: actor trunk grads None/0, critic_node trains")

    # Node pi-loss must not touch any critic parameter.
    for p in actor.parameters():
        p.grad = None
    import train_recurrent_ppo as T
    net = T.PPONet("full")
    net.actor.load_state_dict(actor.state_dict())
    out2 = net(g, x, mask, h0)
    std_rb, std_node = net.stds()
    # Stored rollout samples are constants (detached), exactly as in the
    # PPO update where U_* come from the rollout buffer.
    u_dn = out2["delta_n"].detach() + std_node[0] * torch.randn_like(out2["delta_n"])
    u_db = out2["delta_b"].detach() + std_node[1] * torch.randn_like(out2["delta_b"])
    u_rb = out2["resid_rb"].detach() + std_rb * torch.randn_like(out2["resid_rb"])
    _lp_rb, lp_node, _er, _en = T.dist_logp_parts(
        net, out2["resid_rb"], out2["delta_n"], out2["delta_b"], u_rb, u_dn, u_db, mask)
    pi_node_loss = -(lp_node * mask).sum() / mask.sum().clamp(min=1.0)
    pi_node_loss.backward()
    for name in ("critic", "critic_gru", "critic_node"):
        mod = getattr(net.actor, name)
        assert _is_zero_grad(mod), f"node pi-loss leaked gradient into actor.{name}"
    assert _nonzero_grad(net.actor.node_mlp), "node_mlp received no pi gradient (sanity)"
    print("node pi-loss backward: critic params grads None/0, node_mlp trains")


if __name__ == "__main__":
    test_node_critic_detach()
    print("PASS test_v21_node_critic_detach (1 test)")
