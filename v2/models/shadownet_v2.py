"""ShadowNet-V2 actor-critic (PyTorch reference implementation).

Contract: v2/contracts/CONTRACT.md (shadownet_v2.0).
Branch 1: Tiny-GRU(18 -> 32) via nn.GRUCell (PyTorch gate order r, z, n).
Branch 2: Shared NodeMLP(22 -> 24 -> 2, tanh) applied per active node.
Residual C2 modulation: w = w_base * exp(delta), delta = 2*tanh(raw).
Zero-init output heads => identity with Fixed-C2 (0.20, 0.00, 0.75).
"""
import torch
import torch.nn as nn

G_DIM = 18
LOCAL_DIM = 10
Z_CTX_DIM = 12
NODE_IN = LOCAL_DIM + Z_CTX_DIM
GRU_H = 32
NODE_H = 24


class ShadowNetV2ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(G_DIM, GRU_H)          # gate order (r, z, n)
        self.head_rb = nn.Linear(GRU_H, 1)
        self.head_ctx = nn.Linear(GRU_H, Z_CTX_DIM)
        self.node_mlp = nn.Sequential(
            nn.Linear(NODE_IN, NODE_H), nn.Tanh(), nn.Linear(NODE_H, 2))
        self.critic = nn.Sequential(
            nn.Linear(GRU_H + 2 * NODE_IN, 64), nn.Tanh(), nn.Linear(64, 1))
        self._zero_init_heads()

    def _zero_init_heads(self):
        for lin in (self.head_rb, self.node_mlp[2]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, g, x_local, node_mask, h_prev):
        """g (B,18); x_local (B,N,10); node_mask (B,N) float; h_prev (B,32)."""
        h = self.gru(g, h_prev)
        delta_rb = 0.65 * torch.tanh(self.head_rb(h))            # (B,1)
        rb = torch.clamp(0.20 + delta_rb, 0.0, 0.85)             # (B,1)
        z_ctx = torch.tanh(self.head_ctx(h))                     # (B,12)
        B, N, _ = x_local.shape
        xz = torch.cat([x_local, z_ctx.unsqueeze(1).expand(B, N, Z_CTX_DIM)], dim=2)  # (B,N,22)
        raw = self.node_mlp(xz)                                 # (B,N,2)
        delta = 2.0 * torch.tanh(raw)
        mask = node_mask.unsqueeze(-1)
        delta_n = delta[..., 0] * mask.squeeze(-1)
        delta_b = delta[..., 1] * mask.squeeze(-1)
        # critic: GRU hidden + masked mean/max pooling of node inputs
        m = mask
        denom = m.sum(dim=1).clamp(min=1.0)                       # (B,1)
        mean_pool = (xz * m).sum(dim=1) / denom                   # (B,22)
        neg_inf = torch.finfo(xz.dtype).min
        max_pool = (xz + (m - 1.0) * 1e9).max(dim=1).values       # (B,22)
        value = self.critic(torch.cat([h, mean_pool, max_pool], dim=1))
        return {"h": h, "delta_rb": delta_rb.squeeze(-1), "rb": rb.squeeze(-1),
                "z_ctx": z_ctx, "delta_n": delta_n, "delta_b": delta_b, "value": value.squeeze(-1)}


if __name__ == "__main__":
    torch.manual_seed(0)
    model = ShadowNetV2ActorCritic().eval()
    B, N = 3, 5
    g = torch.randn(B, G_DIM) * 2
    x = torch.randn(B, N, LOCAL_DIM) * 2
    mask = torch.ones(B, N); mask[0, 3:] = 0; mask[1, 4] = 0
    h0 = torch.zeros(B, GRU_H)
    with torch.no_grad():
        out = model(g, x, mask, h0)
    print("zero-init identity: delta_rb", float(out["delta_rb"].abs().max()),
          "delta_n", float(out["delta_n"].abs().max()), "delta_b", float(out["delta_b"].abs().max()),
          "rb", out["rb"].tolist())
    assert float(out["delta_rb"].abs().max()) == 0.0
    assert float(out["delta_n"].abs().max()) == 0.0
    assert float(out["delta_b"].abs().max()) == 0.0
    assert all(abs(v - 0.20) < 1e-7 for v in out["rb"].tolist())
    print("SHADOWNET IDENTITY TEST PASS")
