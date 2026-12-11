import json
import math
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
from ml_core.train_transfer import (
    CKPT_DIR,
    train_deterministic_gcn,
    train_heteroscedastic_model,
)

CAL_JSON_PATH = os.path.join("experiments", "calibration_results.json")
CAL_TEX_PATH = os.path.join("experiments", "calibration_table.tex")


def gaussian_crps(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor) -> float:
    """Computes exact closed-form Continuous Ranked Probability Score for Gaussian predictive distributions."""
    sigma_safe = torch.clamp(sigma, min=1e-5)
    z = (y - mu) / sigma_safe
    phi = torch.exp(-0.5 * (z ** 2)) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    crps = sigma_safe * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))
    return float(crps.mean().item())


def compute_calibration_metrics(
    pred_mu: torch.Tensor,
    pred_std: torch.Tensor,
    target_data,
    n_mc_obs: int = 50,
    seed: int = 999,
) -> dict:
    """
    Evaluates NLL, CRPS, PICP-90, MPIW-90, ECE, and reliability diagram bins
    against out-of-sample noisy post-disaster delay realizations.
    """
    gen = torch.Generator().manual_seed(seed)
    obs_std = torch.exp(0.5 * target_data.y_log_var)
    # Shape: (n_mc_obs, num_edges)
    noise = torch.randn((n_mc_obs, pred_mu.size(0)), generator=gen)
    y_samples = torch.clamp(target_data.y_mean.unsqueeze(0) + obs_std.unsqueeze(0) * noise, min=1.0, max=45.0)

    mu_exp = pred_mu.unsqueeze(0).expand_as(y_samples)
    std_exp = torch.clamp(pred_std, min=1e-4).unsqueeze(0).expand_as(y_samples)

    nll = float(F.gaussian_nll_loss(mu_exp, y_samples, std_exp ** 2).item())
    crps = gaussian_crps(mu_exp, std_exp, y_samples)

    # 90% Prediction Interval Coverage Probability (PICP) & Mean Width (MPIW)
    z_90 = 1.64485
    lower_90 = mu_exp - z_90 * std_exp
    upper_90 = mu_exp + z_90 * std_exp
    picp_90 = float(((y_samples >= lower_90) & (y_samples <= upper_90)).float().mean().item() * 100.0)
    mpiw_90 = float((2.0 * z_90 * pred_std).mean().item())

    # Reliability diagram & Expected Calibration Error across 9 central credible levels
    nominal_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    z_crit = [0.12566, 0.25335, 0.38532, 0.52440, 0.67449, 0.84162, 1.03643, 1.28155, 1.64485]
    empirical_levels = []
    abs_errors = []

    for p_nom, z_val in zip(nominal_levels, z_crit):
        in_band = (y_samples >= (mu_exp - z_val * std_exp)) & (y_samples <= (mu_exp + z_val * std_exp))
        p_emp = float(in_band.float().mean().item())
        empirical_levels.append(round(p_emp, 4))
        abs_errors.append(abs(p_emp - p_nom))

    ece = float(np.mean(abs_errors))

    return {
        "nll": round(nll, 4),
        "crps": round(crps, 4),
        "picp_90_pct": round(picp_90, 2),
        "mpiw_90": round(mpiw_90, 4),
        "ece": round(ece, 4),
        "reliability_curve": {
            "nominal": nominal_levels,
            "empirical": empirical_levels,
        },
    }


def export_calibration_latex(results: dict, out_path: str):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Zero-Shot Uncertainty Calibration Across Cross-Biome Disaster Corridors}",
        r"\label{tab:calibration}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Transfer Direction} & \textbf{Model} & \textbf{NLL} $\downarrow$ & \textbf{CRPS} $\downarrow$ & \textbf{PICP-90 (\%)} & \textbf{ECE} $\downarrow$ \\",
        r"\midrule",
    ]
    dir_labels = {
        "uttarakhand_to_wayanad": r"UK $\rightarrow$ WY",
        "wayanad_to_uttarakhand": r"WY $\rightarrow$ UK",
    }
    model_labels = {
        "Deterministic_GCN": "Det. GCN (Fixed $\\sigma$)",
        "MC_Dropout_STGAT": "MC-Dropout ST-GAT",
        "Deep_Ensemble_STGAT": "Deep Ensemble ST-GAT",
    }
    for exp_key in ("uttarakhand_to_wayanad", "wayanad_to_uttarakhand"):
        for m_key in ("Deterministic_GCN", "MC_Dropout_STGAT", "Deep_Ensemble_STGAT"):
            m = results[exp_key][m_key]
            row = (
                f"{dir_labels[exp_key]} & {model_labels[m_key]} & "
                f"{m['nll']:.3f} & {m['crps']:.3f} & {m['picp_90_pct']:.1f} & {m['ece']:.3f} \\\\"
            )
            lines.append(row)
        if exp_key == "uttarakhand_to_wayanad":
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_calibration_suite():
    _, uk_data, _ = build_region_pyg_dataset("uttarakhand", h3_res=8)
    _, wy_data, _ = build_region_pyg_dataset("wayanad", h3_res=8)

    # Load UK-trained checkpoints from Day 8
    gcn_uk = DeterministicGCNBaseline(node_in_dim=4, edge_in_dim=11, hidden_dim=48)
    gcn_uk.load_state_dict(torch.load(os.path.join(CKPT_DIR, "gcn_uk_trained.pt"), weights_only=True))

    stgat_uk = HeteroscedasticSTGAT(node_in_dim=4, edge_in_dim=11, hidden_dim=48, heads=4, dropout=0.20)
    stgat_uk.load_state_dict(torch.load(os.path.join(CKPT_DIR, "stgat_uk_trained.pt"), weights_only=True))

    ens_uk = DeepEnsembleSTGAT(n_members=5, node_in_dim=4, edge_in_dim=11, hidden_dim=48, heads=4, dropout=0.20)
    ens_uk.load_state_dict(torch.load(os.path.join(CKPT_DIR, "ensemble_uk_trained.pt"), weights_only=True))

    # Train Wayanad-source models for reverse direction calibration
    gcn_wy = train_deterministic_gcn(wy_data, seed=42)
    stgat_wy = train_heteroscedastic_model(wy_data, seed=42)
    ens_wy = DeepEnsembleSTGAT(n_members=5, node_in_dim=4, edge_in_dim=11, hidden_dim=48, heads=4, dropout=0.20)
    for idx in range(5):
        ens_wy.members[idx] = train_heteroscedastic_model(wy_data, seed=100 + idx)

    pairs = [
        ("uttarakhand_to_wayanad", gcn_uk, stgat_uk, ens_uk, wy_data),
        ("wayanad_to_uttarakhand", gcn_wy, stgat_wy, ens_wy, uk_data),
    ]

    cal_results = {}
    for key, gcn_m, stgat_m, ens_m, tgt_data in pairs:
        print(f"\n=== Calibration Evaluation: {key} ===")
        gcn_m.eval()
        with torch.no_grad():
            gcn_mu = gcn_m(tgt_data.x, tgt_data.edge_index, tgt_data.edge_attr)
        gcn_cal = compute_calibration_metrics(gcn_mu, torch.full_like(gcn_mu, 0.25), tgt_data)

        mc_mu, mc_std, _, _ = stgat_m.predict_decomposed(tgt_data, mc_samples=20)
        mc_cal = compute_calibration_metrics(mc_mu, mc_std, tgt_data)

        ens_mu, ens_std, _, _ = ens_m.predict_decomposed(tgt_data)
        ens_cal = compute_calibration_metrics(ens_mu, ens_std, tgt_data)

        cal_results[key] = {
            "Deterministic_GCN": gcn_cal,
            "MC_Dropout_STGAT": mc_cal,
            "Deep_Ensemble_STGAT": ens_cal,
        }
        for name, res in cal_results[key].items():
            summary = {k: v for k, v in res.items() if k != "reliability_curve"}
            print(f"  {name:22s} -> {json.dumps(summary)}")

    with open(CAL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(cal_results, f, indent=2)
    export_calibration_latex(cal_results, CAL_TEX_PATH)
    print(f"\nSaved calibration metrics to {CAL_JSON_PATH} and {CAL_TEX_PATH}")


if __name__ == "__main__":
    run_calibration_suite()