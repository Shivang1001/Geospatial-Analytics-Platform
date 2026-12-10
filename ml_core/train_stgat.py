import os
import torch
import torch.nn.functional as F
from ml_core.graph_builder import (
    DEFAULT_BBOX,
    build_spatial_road_graph,
    enrich_with_dem_slope,
    fetch_hazards_from_dynamodb,
)
from ml_core.st_gat_model import UncertaintySTGAT

WEIGHTS_PATH = os.path.join("ml_core", "stgat_weights.pt")


def generate_physics_informed_targets(pyg_data, n_episodes: int = 120, seed: int = 42) -> torch.Tensor:
    """
    Simulates multi-episode monsoon flood + slope failure realizations grounded in
    physical edge attributes (mean_hazard, max_hazard, epistemic uncertainty, road length).
    """
    gen = torch.Generator().manual_seed(seed)
    edge_attr = pyg_data.edge_attr  # [log_len, log_time, mean_haz, max_haz, uncertainty]
    mean_haz = edge_attr[:, 2]
    max_haz = edge_attr[:, 3]
    uncert = edge_attr[:, 4]

    # True latent delay multiplier grows nonlinearly with composite flood/slope hazard
    true_mu = 1.0 + 6.5 * (mean_haz ** 2) + 2.5 * (max_haz ** 3)
    # Heteroscedastic noise scales with satellite/DEM uncertainty and hazard intensity
    true_sigma = 0.08 + 1.8 * uncert + 1.5 * mean_haz

    eps = torch.randn((n_episodes, edge_attr.size(0)), generator=gen)
    targets = torch.clamp(true_mu.unsqueeze(0) + true_sigma.unsqueeze(0) * eps, min=1.0, max=40.0)
    return targets


def train_model(epochs: int = 150, lr: float = 3e-3):
    torch.manual_seed(42)
    hazards = enrich_with_dem_slope(DEFAULT_BBOX, fetch_hazards_from_dynamodb())
    _, pyg_data = build_spatial_road_graph(DEFAULT_BBOX, hazards)

    targets = generate_physics_informed_targets(pyg_data, n_episodes=120)
    model = UncertaintySTGAT(node_in_dim=3, edge_in_dim=5, hidden_dim=32, dropout=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for epoch in range(1, epochs + 1):
        ep_idx = epoch % targets.size(0)
        y_target = targets[ep_idx]

        optimizer.zero_grad()
        pred_mu, pred_std = model(pyg_data.x, pyg_data.edge_index, pyg_data.edge_attr)
        loss = F.gaussian_nll_loss(pred_mu, y_target, pred_std ** 2)
        loss.backward()
        optimizer.step()

        if epoch % 30 == 0 or epoch == 1:
            mae = torch.mean(torch.abs(pred_mu - targets.mean(dim=0))).item()
            print(f"Epoch {epoch:03d}/{epochs} | Gaussian NLL: {loss.item():.4f} | Mean Delay MAE: {mae:.4f}x")

    torch.save(model.state_dict(), WEIGHTS_PATH)
    print(f"Saved calibrated ST-GAT checkpoint to {WEIGHTS_PATH}")


if __name__ == "__main__":
    train_model()