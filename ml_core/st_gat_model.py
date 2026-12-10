import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


class UncertaintySTGAT(nn.Module):
    """
    Spatio-Temporal Graph Attention Network predicting road edge traversal delay
    distributions (expected multiplier mu and predictive std sigma) under multi-hazard stress.
    """

    def __init__(self, node_in_dim: int = 3, edge_in_dim: int = 5, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.dropout_p = dropout
        self.gat1 = GATv2Conv(node_in_dim, hidden_dim, heads=2, edge_dim=edge_in_dim, concat=True)
        self.gat2 = GATv2Conv(hidden_dim * 2, hidden_dim, heads=1, edge_dim=edge_in_dim, concat=False)

        edge_mlp_in = hidden_dim * 2 + edge_in_dim
        self.edge_head = nn.Sequential(
            nn.Linear(edge_mlp_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 2),  # [raw_delay_shift, log_aleatoric_var]
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.elu(self.gat1(x, edge_index, edge_attr))
        h = F.dropout(h, p=self.dropout_p, training=True)  # Kept active at inference for MC-Dropout
        h = F.elu(self.gat2(h, edge_index, edge_attr))

        src, dst = edge_index
        edge_repr = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        out = self.edge_head(edge_repr)

        # Delay multiplier >= 1.0 (1.0 = free-flow speed; >1.0 = flood/landslide slowdown)
        delay_mult = 1.0 + F.softplus(out[:, 0])
        aleatoric_std = torch.exp(0.5 * torch.clamp(out[:, 1], -6.0, 2.0))
        return delay_mult, aleatoric_std

    @torch.no_grad()
    def predict_with_uncertainty(self, data, mc_samples: int = 15) -> tuple[torch.Tensor, torch.Tensor]:
        """Decomposes epistemic (model) and aleatoric (data) uncertainty via MC-Dropout."""
        preds = [self.forward(data.x, data.edge_index, data.edge_attr) for _ in range(mc_samples)]
        means = torch.stack([p[0] for p in preds], dim=0)
        aleatoric = torch.stack([p[1] for p in preds], dim=0)

        total_mean = means.mean(dim=0)
        total_std = torch.sqrt(means.var(dim=0) + (aleatoric ** 2).mean(dim=0))
        return total_mean, total_std