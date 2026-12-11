import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from ml_core.multiregion_graph import build_region_pyg_dataset
from ml_core.st_gat_v2 import (
    DeepEnsembleSTGAT,
    DeterministicGCNBaseline,
    HeteroscedasticSTGAT,
)

CKPT_DIR = os.path.join("ml_core", "checkpoints")
RESULTS_PATH = os.path.join("experiments", "transfer_results.json")


def sample_noisy_observations(pyg_data, generator: torch.Generator) -> torch.Tensor:
    """Draws physical post-disaster delay observations scaled by sensor uncertainty."""
    obs_std = torch.exp(0.5 * pyg_data.y_log_var)
    noise = torch.randn(pyg_data.y_mean.shape, generator=generator)
    return torch.clamp(pyg_data.y_mean + obs_std * noise, min=1.0, max=45.0)


def train_heteroscedastic_model(train_data, epochs: int = 220, lr: float = 2.5e-3, seed: int = 42) -> HeteroscedasticSTGAT:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = HeteroscedasticSTGAT(node_in_dim=4, edge_in_dim=11, hidden_dim=48, heads=4, dropout=0.20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    for _ in range(epochs):
        y_obs = sample_noisy_observations(train_data, gen)
        optimizer.zero_grad()
        pred_mu, pred_std = model(train_data.x, train_data.edge_index, train_data.edge_attr)
        loss = F.gaussian_nll_loss(pred_mu, y_obs, pred_std ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()
    return model


def train_deterministic_gcn(train_data, epochs: int = 220, lr: float = 2.5e-3, seed: int = 42) -> DeterministicGCNBaseline:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = DeterministicGCNBaseline(node_in_dim=4, edge_in_dim=11, hidden_dim=48)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for _ in range(epochs):
        y_obs = sample_noisy_observations(train_data, gen)
        optimizer.zero_grad()
        pred_mu = model(train_data.x, train_data.edge_index, train_data.edge_attr)
        loss = F.smooth_l1_loss(pred_mu, y_obs)
        loss.backward()
        optimizer.step()
    return model


def evaluate_predictions(pred_mu: torch.Tensor, pred_std: torch.Tensor, target_data) -> dict:
    y_true = target_data.y_mean
    mae = float(torch.mean(torch.abs(pred_mu - y_true)).item())
    rmse = float(torch.sqrt(torch.mean((pred_mu - y_true) ** 2)).item())
    nll = float(F.gaussian_nll_loss(pred_mu, y_true, pred_std ** 2).item())

    # High-disruption subset (y_true > 1.5x) accuracy
    disrupted_mask = y_true > 1.5
    if disrupted_mask.any():
        hotspot_mae = float(torch.mean(torch.abs(pred_mu[disrupted_mask] - y_true[disrupted_mask])).item())
    else:
        hotspot_mae = mae

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "hotspot_mae": round(hotspot_mae, 4),
        "gaussian_nll": round(nll, 4),
        "mean_pred_std": round(float(pred_std.mean().item()), 4),
    }


def run_cross_region_experiments():
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    _, uk_data, _ = build_region_pyg_dataset("uttarakhand", h3_res=8)
    _, wy_data, _ = build_region_pyg_dataset("wayanad", h3_res=8)

    experiments = [
        ("uttarakhand_to_wayanad", "Uttarakhand (2023 Floods)", uk_data, "Wayanad (2024 Landslides)", wy_data),
        ("wayanad_to_uttarakhand", "Wayanad (2024 Landslides)", wy_data, "Uttarakhand (2023 Floods)", uk_data),
    ]

    all_results = {}
    for exp_key, src_name, src_data, tgt_name, tgt_data in experiments:
        print(f"\n=== Zero-Shot Transfer: {src_name} -> {tgt_name} ===")

        # 1. Deterministic GCN Baseline (uses fixed nominal sigma=0.25 for NLL comparison)
        gcn = train_deterministic_gcn(src_data, seed=42)
        gcn.eval()
        with torch.no_grad():
            gcn_mu = gcn(tgt_data.x, tgt_data.edge_index, tgt_data.edge_attr)
        gcn_metrics = evaluate_predictions(gcn_mu, torch.full_like(gcn_mu, 0.25), tgt_data)

        # 2. MC-Dropout Heteroscedastic ST-GAT (Proposed)
        stgat = train_heteroscedastic_model(src_data, seed=42)
        mc_mu, mc_tot_std, mc_epi_std, mc_ale_std = stgat.predict_decomposed(tgt_data, mc_samples=20)
        mc_metrics = evaluate_predictions(mc_mu, mc_tot_std, tgt_data)
        mc_metrics["mean_epistemic_std"] = round(float(mc_epi_std.mean().item()), 4)
        mc_metrics["mean_aleatoric_std"] = round(float(mc_ale_std.mean().item()), 4)

        # 3. 5-Member Deep Ensemble ST-GAT
        ensemble = DeepEnsembleSTGAT(n_members=5, node_in_dim=4, edge_in_dim=11, hidden_dim=48, heads=4, dropout=0.20)
        for m_idx in range(5):
            ensemble.members[m_idx] = train_heteroscedastic_model(src_data, seed=100 + m_idx)
        ens_mu, ens_tot_std, ens_epi_std, ens_ale_std = ensemble.predict_decomposed(tgt_data)
        ens_metrics = evaluate_predictions(ens_mu, ens_tot_std, tgt_data)
        ens_metrics["mean_epistemic_std"] = round(float(ens_epi_std.mean().item()), 4)
        ens_metrics["mean_aleatoric_std"] = round(float(ens_ale_std.mean().item()), 4)

        all_results[exp_key] = {
            "source": src_name,
            "target": tgt_name,
            "Deterministic_GCN": gcn_metrics,
            "MC_Dropout_STGAT": mc_metrics,
            "Deep_Ensemble_STGAT": ens_metrics,
        }

        for model_name, stats in [
            ("Deterministic GCN", gcn_metrics),
            ("MC-Dropout ST-GAT", mc_metrics),
            ("Deep Ensemble ST-GAT", ens_metrics),
        ]:
            print(f"  {model_name:22s} -> {json.dumps(stats)}")

        if exp_key == "uttarakhand_to_wayanad":
            torch.save(stgat.state_dict(), os.path.join(CKPT_DIR, "stgat_uk_trained.pt"))
            torch.save(ensemble.state_dict(), os.path.join(CKPT_DIR, "ensemble_uk_trained.pt"))
            torch.save(gcn.state_dict(), os.path.join(CKPT_DIR, "gcn_uk_trained.pt"))

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved cross-biome transfer results to {RESULTS_PATH} and checkpoints to {CKPT_DIR}/")


if __name__ == "__main__":
    run_cross_region_experiments()