"""ShadowNet-V2 actor-critic (PyTorch reference implementation).

Contract: v2/contracts/CONTRACT.md (shadownet_v2.0, V2.1 amendments).
Branch 1: Tiny-GRU(18 -> 32) via nn.GRUCell (PyTorch gate order r, z, n).
Branch 2: Shared NodeMLP(22 -> 24 -> 2, tanh) applied per active node.
Residual C2 modulation: w = w_base * exp(delta), delta = 2*tanh(raw).
V2.1 r_b (Wave2 Tobit): Rule-Proactive-Queue base rb_base (see rb_base.py)
plus a learned latent residual mu_rb = RESID_SCALE*tanh(head_rb(h)) with
RESID_SCALE = 1.0 (overrides rb_base.BASE_POLICY["resid_scale"]=0.45, which is
frozen/forbidden here; the JSON exporter writes resid_scale=1.0 into
base_policy so the NumPy/Java twin reads the same scale from bp).
Latent mean m = rb_base + mu_rb; training samples Z ~ N(m, sigma_rb) and the
executed action is clip(Z, 0, 0.45) (censored/Tobit logp in the trainer).
Deterministic action rb_det = clip(m, 0, 0.45). Zero-init head_rb => mu_rb = 0
=> m = rb_base => rb_det == rb_base exactly (delta_rb = rb - 0.20).
Training-only per-node critic (critic_node) is never exported.
"""
import torch
import torch.nn as nn

from rb_base import BASE_POLICY, C_NOM_RB, LOG1P_8000

G_DIM = 18
LOCAL_DIM = 10
Z_CTX_DIM = 12
NODE_IN = LOCAL_DIM + Z_CTX_DIM
GRU_H = 32
NODE_H = 24
# Wave2: latent residual scale. NOT BASE_POLICY["resid_scale"] (0.45, in the
# forbidden rb_base.py); exported JSON overrides resid_scale to this value.
RESID_SCALE = 1.0


class ShadowNetV2ActorCritic(nn.Module):
    def __init__(self, init_gain=0.0):
        super().__init__()
        self.gru = nn.GRUCell(G_DIM, GRU_H)          # gate order (r, z, n)
        self.head_rb = nn.Linear(GRU_H, 1)
        self.head_ctx = nn.Linear(GRU_H, Z_CTX_DIM)
        self.node_mlp = nn.Sequential(
            nn.Linear(NODE_IN, NODE_H), nn.Tanh(), nn.Linear(NODE_H, 2))
        # The critic has its own GRU so its loss can never hijack the actor's
        # hidden state. Never exported (JSON schema/inference unchanged).
        self.critic_gru = nn.GRUCell(G_DIM, GRU_H)
        self.critic = nn.Sequential(
            nn.Linear(GRU_H + 2 * NODE_IN, 64), nn.Tanh(), nn.Linear(64, 1))
        # V2.1 Pillar 3: training-only per-node critic. Input is
        # concat(h_c, xz.detach()) so value gradients can never reach the
        # actor trunk (GRU / head_ctx / head_rb / node_mlp) by construction.
        # The "critic_node" name keeps the actor.critic prefix so existing
        # critic-parameter filters (incl. test_ppo_overfit_sanity) catch it.
        # Never exported: the JSON actor stays 6023 params.
        self.critic_node = nn.Sequential(
            nn.Linear(GRU_H + NODE_IN, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self._zero_init_heads(init_gain)

    def _zero_init_heads(self, gain=0.0):
        """Head init: exact zeros (parity/identity tests) or tiny orthogonal weights.

        Tiny orthogonal (gain=0.01) keeps the step-0 policy within <0.3% of
        Fixed-C2 while letting gradients flow into W1/head_ctx/GRU from update 1.
        """
        for lin in (self.head_rb, self.node_mlp[2]):
            if gain and gain > 0:
                nn.init.orthogonal_(lin.weight, gain=float(gain))
            else:
                nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    @staticmethod
    def _rb_base_torch(g, x_local, node_mask):
        """Torch twin of rb_base_np (rb_base.py): identical semantics."""
        bp = BASE_POLICY
        qb_i = C_NOM_RB * torch.expm1(torch.clamp(x_local[..., 1], -10.0, 10.0)) * node_mask
        qb = qb_i.sum(1)
        bcap = torch.expm1(torch.clamp(g[:, 10], 0.0, 1.0) * LOG1P_8000)
        finite = g[:, 10] > 1e-6
        ratio = torch.where(finite, qb / torch.clamp(bcap, min=1.0), torch.zeros_like(qb))
        active = (ratio > bp["ratio_threshold"]) | (g[:, 14] > bp["g14_threshold"])
        return torch.where(active,
                           bp["rb_lo"] + bp["rb_slope"] * torch.clamp(ratio, max=1.0),
                           torch.zeros_like(ratio))

    def forward(self, g, x_local, node_mask, h_prev, hc_prev=None):
        """g (B,18); x_local (B,N,10); node_mask (B,N) float; h/hc_prev (B,32)."""
        h = self.gru(g, h_prev)
        hc = self.critic_gru(g, hc_prev if hc_prev is not None else torch.zeros_like(h_prev))
        # Wave2 Tobit: mu_rb is the latent residual; the Gaussian/Tobit mean is
        # m = rb_base + mu_rb. The trainer samples latent Z ~ N(m, sigma_rb),
        # evaluates the censored logp on Z (never on clip(Z)), and executes
        # clip(Z, 0, 0.45); gradients flow via m even where clip(Z) saturates.
        # "resid_rb" is kept as an alias of mu_rb for backward compatibility;
        # "delta_rb" keeps executed-mean semantics (rb_mean - 0.20) for
        # TorchMeanPolicy/NumpyMeanPolicy compatibility; "rb" is the
        # straight-through estimator (value clip(m), mu_rb gradient).
        _bp = BASE_POLICY
        resid_rb = (RESID_SCALE * torch.tanh(self.head_rb(h))).squeeze(-1)   # mu_rb (B,)
        rb_base_d = self._rb_base_torch(g, x_local, node_mask).detach()
        rb_latent_mean = rb_base_d + resid_rb                       # m
        rb_mean = torch.clamp(rb_latent_mean, _bp["rb_min"], _bp["rb_max"])  # rb_det
        rb = rb_latent_mean + (rb_mean - rb_latent_mean).detach()   # straight-through
        delta_rb = rb - 0.20
        z_ctx = torch.tanh(self.head_ctx(h))                     # (B,12)
        B, N, _ = x_local.shape
        xz = torch.cat([x_local, z_ctx.unsqueeze(1).expand(B, N, Z_CTX_DIM)], dim=2)  # (B,N,22)
        raw = self.node_mlp(xz)                                 # (B,N,2)
        delta = 2.0 * torch.tanh(raw)
        mask = node_mask.unsqueeze(-1)
        delta_n = delta[..., 0] * mask.squeeze(-1)
        delta_b = delta[..., 1] * mask.squeeze(-1)
        # critic: GRU hidden + masked mean/max pooling of node inputs.
        # Pooling is DETACHED from the actor trunk: otherwise the value loss
        # (critic_head raw grad ~168 vs head_rb ~0.46) backpropagates through
        # head_ctx/GRU/node_mlp and the shared clip_grad_norm_ starves the
        # actual policy gradient (research2/research3 receipts).
        m = mask
        denom = m.sum(dim=1).clamp(min=1.0)                       # (B,1)
        xzd = xz.detach()
        mean_pool = (xzd * m).sum(dim=1) / denom                  # (B,22)
        max_pool = (xzd + (m - 1.0) * 1e9).max(dim=1).values      # (B,22)
        value = self.critic(torch.cat([hc, mean_pool, max_pool], dim=1))
        # V2.1 Pillar 3: per-node value from critic hidden + DETACHED node
        # inputs. Zero critic->actor leakage by construction.
        v_node_in = torch.cat([hc.unsqueeze(1).expand(B, N, GRU_H), xz.detach()], dim=2)
        v_node = self.critic_node(v_node_in).squeeze(-1) * node_mask   # (B,N)
        return {"h": h, "hc": hc, "delta_rb": delta_rb, "resid_rb": resid_rb,
                "mu_rb": resid_rb, "rb_latent_mean": rb_latent_mean, "rb_det": rb_mean,
                "rb": rb, "rb_base": rb_base_d, "rb_mean": rb_mean,
                "z_ctx": z_ctx, "delta_n": delta_n, "delta_b": delta_b,
                "value": value.squeeze(-1), "v_node": v_node}


if __name__ == "__main__":
    torch.manual_seed(0)
    model = ShadowNetV2ActorCritic().eval()
    B, N = 3, 5
    g = torch.randn(B, G_DIM) * 2
    x = torch.randn(B, N, LOCAL_DIM) * 2
    # Realistic causal domain for the rb_base identity: x[...,1] = log1p(qb/C)
    # >= 0, g[:,10] in [0,1], g[:,14] >= 0 (observer outputs satisfy this).
    g[:, 10] = torch.clamp(g[:, 10].abs(), 0.0, 1.0); g[:, 14] = g[:, 14].abs()
    x[..., 1] = x[..., 1].abs()
    mask = torch.ones(B, N); mask[0, 3:] = 0; mask[1, 4] = 0
    h0 = torch.zeros(B, GRU_H)
    with torch.no_grad():
        out = model(g, x, mask, h0)
    # V2.1 identity: zero-init head_rb => resid_rb == 0 => rb == rb_base
    # exactly, delta_n == delta_b == 0, delta_rb == rb_base - 0.20.
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    from rb_base import rb_base_np
    rb_base_ref = rb_base_np(g.numpy().astype("float64"), x.numpy().astype("float64"),
                             mask.numpy().astype("float64"))
    print("zero-init identity: resid_rb", float(out["resid_rb"].abs().max()),
          "delta_n", float(out["delta_n"].abs().max()), "delta_b", float(out["delta_b"].abs().max()),
          "rb", out["rb"].tolist(), "rb_base_ref", rb_base_ref.tolist())
    assert float(out["resid_rb"].abs().max()) == 0.0
    assert float(out["delta_n"].abs().max()) == 0.0
    assert float(out["delta_b"].abs().max()) == 0.0
    assert float((out["rb"].numpy().astype("float64") - rb_base_ref).__abs__().max()) < 1e-7
    assert float((out["delta_rb"].numpy().astype("float64") - (rb_base_ref - 0.20)).__abs__().max()) < 1e-7
    # Wave2 Tobit: mu_rb == 0 => latent mean m == rb_base, rb_det == rb exactly.
    assert float(out["mu_rb"].abs().max()) == 0.0
    assert float((out["rb_latent_mean"].numpy().astype("float64") - rb_base_ref).__abs__().max()) < 1e-7
    assert float((out["rb_det"].numpy() - out["rb"].numpy()).__abs__().max()) == 0.0
    print("SHADOWNET IDENTITY TEST PASS (resid_scale=%g)" % RESID_SCALE)
