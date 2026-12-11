import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv


class HeteroscedasticSTGAT(nn.Module):
    """
    Edge-conditioned GATv2 network predicting road-segment delay multipliers
    with decomposed epistemic (MC-Dropout) and aleatoric (heteroscedastic NLL) uncertainty.
    """

    def __init__(
        self,
        node_in_dim: int = 4,
        edge_in_dim: int = 11,
        hidden_dim: int = 48,
        heads: int = 4,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.gat1 = GATv2Conv(
            hidden_dim, hidden_dim, heads=heads, concat=False, edge_dim=hidden_dim, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.gat2 = GATv2Conv(
            hidden_dim, hidden_dim, heads=heads, concat=False, edge_dim=hidden_dim, dropout=dropout
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),  # [raw_delay_shift, raw_aleatoric_log_var]
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.node_encoder(x)
        e_emb = self.edge_encoder(edge_attr)

        h1 = F.silu(self.norm1(h + self.dropout(self.gat1(h, edge_index, edge_attr=e_emb))))
        h2 = F.silu(self.norm2(h1 + self.dropout(self.gat2(h1, edge_index, edge_attr=e_emb))))

        src, dst = edge_index[0], edge_index[1]
        pair_feat = torch.cat([h2[src], h2[dst], e_emb], dim=-1)
        out = self.edge_head(pair_feat)

        # Delay multiplier strictly >= 1.0
        mu = 1.0 + F.softplus(out[:, 0])
        log_var = torch.clamp(out[:, 1], min=-6.0, max=4.0)
        aleatoric_std = torch.exp(0.5 * log_var)
        return mu, aleatoric_std

    @torch.no_grad()
    def predict_decomposed(
        self, data, mc_samples: int = 20
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Runs K stochastic MC-Dropout passes while keeping LayerNorm deterministic.
        Returns: (mean_mu, total_std, epistemic_std, aleatoric_std)
        """
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

        mus, aleatoric_vars = [], []
        for _ in range(mc_samples):
            mu, a_std = self.forward(data.x, data.edge_index, data.edge_attr)
            mus.append(mu)
            aleatoric_vars.append(a_std ** 2)

        self.eval()
        mu_stack = torch.stack(mus, dim=0)
        var_stack = torch.stack(aleatoric_vars, dim=0)

        mean_mu = mu_stack.mean(dim=0)
        epistemic_var = mu_stack.var(dim=0, unbiased=False)
        aleatoric_var = var_stack.mean(dim=0)
        total_std = torch.sqrt(epistemic_var + aleatoric_var + 1e-8)

        return (
            mean_mu,
            total_std,
            torch.sqrt(epistemic_var + 1e-8),
            torch.sqrt(aleatoric_var + 1e-8),
        )


class DeepEnsembleSTGAT(nn.Module):
    """5-member Deep Ensemble baseline combining predictive means and variances."""

    def __init__(self, n_members: int = 5, **kwargs):
        super().__init__()
        self.members = nn.ModuleList([HeteroscedasticSTGAT(**kwargs) for _ in range(n_members)])

    @torch.no_grad()
    def predict_decomposed(
        self, data
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mus, aleatoric_vars = [], []
        for member in self.members:
            member.eval()
            mu, a_std = member(data.x, data.edge_index, data.edge_attr)
            mus.append(mu)
            aleatoric_vars.append(a_std ** 2)

        mu_stack = torch.stack(mus, dim=0)
        var_stack = torch.stack(aleatoric_vars, dim=0)

        mean_mu = mu_stack.mean(dim=0)
        epistemic_var = mu_stack.var(dim=0, unbiased=False)
        aleatoric_var = var_stack.mean(dim=0)
        total_std = torch.sqrt(epistemic_var + aleatoric_var + 1e-8)

        return (
            mean_mu,
            total_std,
            torch.sqrt(epistemic_var + 1e-8),
            torch.sqrt(aleatoric_var + 1e-8),
        )


class DeterministicGCNBaseline(nn.Module):
    """Uncalibrated point-estimate GCN baseline without edge attention or NLL variance."""

    def __init__(self, node_in_dim: int = 4, edge_in_dim: int = 11, hidden_dim: int = 48):
        super().__init__()
        self.node_enc = nn.Linear(node_in_dim, hidden_dim)
        self.gcn1 = GCNConv(hidden_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.node_enc(x))
        h = F.relu(self.gcn1(h, edge_index))
        h = F.relu(self.gcn2(h, edge_index))
        pair = torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr], dim=-1)
        return 1.0 + F.softplus(self.edge_mlp(pair).squeeze(-1))