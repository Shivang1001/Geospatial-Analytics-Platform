import json
import os
import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection, PolyCollection
from ml_core.multiregion_graph import DATA_PATH, build_region_pyg_dataset
from ml_core.st_gat_v2 import HeteroscedasticSTGAT
from ml_core.train_transfer import CKPT_DIR

FIG_DIR = os.path.join("paper", "figures")

# Configure Q1 journal typography (TrueType font embedding + clean serif/sans styling)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_dual_format(fig: plt.Figure, stem: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Exported {pdf_path} (+ PNG preview)")


def plot_fig1_spatial_corridors():
    """Fig 1: Dual-region H3 multi-sensor hazard choropleth + OSMnx disrupted road segments."""
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    panels = [
        ("uttarakhand", "(a) Uttarakhand Corridor (2023 Floods, |E| = 978)"),
        ("wayanad", "(b) Wayanad Corridor (2024 Landslides, |E| = 18,809)"),
    ]

    last_poly = None
    for ax, (reg_key, title) in zip(axes, panels):
        h3_map = dataset[reg_key]["h3_grids"]["res_8"]
        polys, vals = [], []
        for cell, info in h3_map.items():
            boundary = h3.cell_to_boundary(cell)
            polys.append([(lon, lat) for lat, lon in boundary])
            vals.append(float(info["mean_hazard"]))

        poly_col = PolyCollection(
            polys,
            array=np.array(vals),
            cmap="YlOrRd",
            clim=(0.0, 0.55),
            edgecolors="#475569",
            linewidths=0.18,
            alpha=0.82,
        )
        ax.add_collection(poly_col)
        last_poly = poly_col

        G, pyg_data, _ = build_region_pyg_dataset(reg_key, h3_res=8)
        normal_lines, disrupted_lines = [], []
        for idx, (u, v, _) in enumerate(G.edges(keys=True)):
            seg = [(float(G.nodes[u]["x"]), float(G.nodes[u]["y"])), (float(G.nodes[v]["x"]), float(G.nodes[v]["y"]))]
            if float(pyg_data.y_mean[idx].item()) > 1.5:
                disrupted_lines.append(seg)
            else:
                normal_lines.append(seg)

        ax.add_collection(LineCollection(normal_lines, colors="#1e293b", linewidths=0.45, alpha=0.55, label="Nominal Road Network"))
        if disrupted_lines:
            ax.add_collection(LineCollection(disrupted_lines, colors="#0284c7", linewidths=1.55, alpha=0.95, label="Disrupted Segments ($y_e > 1.5\\times$)"))

        bbox = dataset[reg_key]["metadata"]["bbox"]
        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

    cbar = fig.colorbar(last_poly, ax=axes, orientation="vertical", fraction=0.022, pad=0.02)
    cbar.set_label("Fused Multi-Sensor H3 Hazard Index ($\\bar{h}_c$)")
    save_dual_format(fig, "fig1_spatial_corridors")


def plot_fig2_uncertainty_calibration():
    """Fig 2: Cross-biome reliability diagram + epistemic/aleatoric decomposition."""
    cal_path = os.path.join("experiments", "calibration_results.json")
    with open(cal_path, "r", encoding="utf-8") as f:
        cal = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Panel (a): Reliability curve on Wayanad -> Uttarakhand zero-shot transfer
    wy_uk = cal["wayanad_to_uttarakhand"]
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.3, label="Ideal Calibration ($y = x$)")

    styles = [
        ("Deterministic_GCN", "Det. GCN (Fixed $\\sigma$)", "#ef4444", "s"),
        ("Deep_Ensemble_STGAT", "Deep Ensemble ST-GAT", "#2563eb", "^"),
        ("MC_Dropout_STGAT", "MC-Dropout ST-GAT (Ours)", "#10b981", "o"),
    ]
    for m_key, label, color, marker in styles:
        curve = wy_uk[m_key]["reliability_curve"]
        ece = wy_uk[m_key]["ece"]
        picp = wy_uk[m_key]["picp_90_pct"]
        ax1.plot(
            curve["nominal"],
            curve["empirical"],
            marker=marker,
            markersize=5.5,
            linewidth=2.0,
            color=color,
            label=f"{label} (ECE={ece:.3f}, PICP={picp:.1f}%)",
        )

    ax1.set_xlim(0.05, 0.95)
    ax1.set_ylim(0.05, 0.95)
    ax1.set_title("(a) Zero-Shot Reliability Diagram (WY $\\rightarrow$ UK)")
    ax1.set_xlabel("Nominal Prediction Interval Coverage")
    ax1.set_ylabel("Empirical Coverage Probability")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # Panel (b): Epistemic vs. Aleatoric Decomposition across Hazard Regimes on Uttarakhand
    _, uk_data, _ = build_region_pyg_dataset("uttarakhand", h3_res=8)
    stgat = HeteroscedasticSTGAT(node_in_dim=4, edge_in_dim=11, hidden_dim=48, heads=4, dropout=0.20)
    stgat.load_state_dict(torch.load(os.path.join(CKPT_DIR, "stgat_uk_trained.pt"), weights_only=True))
    _, _, epi_std, ale_std = stgat.predict_decomposed(uk_data, mc_samples=20)

    haz = uk_data.edge_attr[:, 4].numpy()
    epi = epi_std.numpy()
    ale = ale_std.numpy()

    regimes = [
        ("Low Hazard\n($\\bar{h}_e < 0.12$)", haz < 0.12),
        ("Moderate Hazard\n($0.12 \\leq \\bar{h}_e < 0.22$)", (haz >= 0.12) & (haz < 0.22)),
        ("High Hazard\n($\\bar{h}_e \\geq 0.22$)", haz >= 0.22),
    ]
    labels = [r[0] for r in regimes]
    ale_means = [float(np.mean(ale[r[1]])) for r in regimes]
    epi_means = [float(np.mean(epi[r[1]])) for r in regimes]

    x = np.arange(len(labels))
    width = 0.52
    ax2.bar(x, ale_means, width, label="Aleatoric Uncertainty ($\\hat{\\sigma}_{\\mathrm{ale}}$, Sensor/Cloud Noise)", color="#38bdf8", edgecolor="#0f172a")
    ax2.bar(x, epi_means, width, bottom=ale_means, label="Epistemic Uncertainty ($\\hat{\\sigma}_{\\mathrm{epi}}$, Model/OOD)", color="#f59e0b", edgecolor="#0f172a")

    for i, (a_v, e_v) in enumerate(zip(ale_means, epi_means)):
        ax2.text(i, a_v + e_v + 0.012, f"Total: {a_v + e_v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max(a + e for a, e in zip(ale_means, epi_means)) * 1.24)
    ax2.set_title("(b) Decomposed Predictive Uncertainty by Hazard Regime")
    ax2.set_ylabel("Predicted Delay Standard Deviation ($\\hat{\\sigma}_e$)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    plt.tight_layout()
    save_dual_format(fig, "fig2_uncertainty_calibration")


def plot_fig3_pareto_sensitivity():
    """Fig 3: Risk-aversion Pareto frontier, H3 resolution scaling, and CVaR quantile sensitivity."""
    sens_path = os.path.join("experiments", "sensitivity_results.json")
    with open(sens_path, "r", encoding="utf-8") as f:
        sens = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # Panel (a): Wayanad Pareto Trade-off across lambda
    wy_curve = sens["pareto_lambda_sweep"]["wayanad"]
    mean_t = [p["mean_evac_min"] for p in wy_curve]
    cvar_t = [p["cvar_90_min"] for p in wy_curve]
    lams = [p["lambda"] for p in wy_curve]

    ax1.plot(mean_t, cvar_t, marker="o", color="#0d9488", linewidth=2.0, markersize=6)
    for m_v, c_v, lam in zip(mean_t, cvar_t, lams):
        offset_y = 0.35 if lam != 1.0 else -0.65
        ax1.annotate(f"$\\lambda={lam}$", (m_v, c_v), xytext=(4, offset_y * 8), textcoords="offset points", fontsize=7.8)
    ax1.set_title("(a) Risk-Aversion Trade-Off (Wayanad)")
    ax1.set_xlabel("Mean Evacuation Time (min)")
    ax1.set_ylabel("Worst-Decile $\\mathrm{CVaR}_{0.90}$ Time (min)")
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel (b): H3 Spatial Granularity Sensitivity (r = 7, 8, 9)
    h3_rows = sens["h3_resolution_sweep"]
    res_labels = [f"r={r['h3_res']}\n({r['cell_area_km2']} km²)" for r in h3_rows]
    surv_rates = [r["survival_rate_pct"] for r in h3_rows]
    mean_evac = [r["mean_evac_min"] for r in h3_rows]

    x_h3 = np.arange(len(res_labels))
    bars = ax2.bar(x_h3, surv_rates, width=0.48, color="#2563eb", alpha=0.88, label="Survival Rate (%)")
    ax2.set_xticks(x_h3)
    ax2.set_xticklabels(res_labels)
    ax2.set_ylim(0, max(surv_rates) * 1.35)
    ax2.set_ylabel("Mission Survival Rate (%)", color="#1d4ed8")
    ax2.set_title("(b) H3 Resolution Sensitivity (Uttarakhand)")
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.18, f"{b.get_height():.2f}%", ha="center", fontsize=8)

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.plot(x_h3, mean_evac, color="#dc2626", marker="s", linewidth=2.0, label="Mean Time (min)")
    ax2_twin.set_ylim(min(mean_evac) - 4, max(mean_evac) + 4)
    ax2_twin.set_ylabel("Mean Evacuation Time (min)", color="#dc2626")

    # Panel (c): Confidence Quantile alpha sensitivity
    alpha_rows = sens["quantile_alpha_sweep"]
    a_labels = [f"$\\alpha = {r['alpha']:.2f}$" for r in alpha_rows]
    a_surv = [r["survival_rate_pct"] for r in alpha_rows]
    a_cvar = [r["cvar_90_min"] for r in alpha_rows]

    x_a = np.arange(len(a_labels))
    bars_a = ax3.bar(x_a, a_surv, width=0.48, color="#10b981", alpha=0.9)
    ax3.set_xticks(x_a)
    ax3.set_xticklabels(a_labels)
    ax3.set_ylim(0, max(a_surv) * 1.35)
    ax3.set_ylabel("Mission Survival Rate (%)")
    ax3.set_title("(c) CVaR Tail Quantile Sensitivity ($\\lambda=2.5$)")
    for b, cv in zip(bars_a, a_cvar):
        ax3.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.18, f"{b.get_height():.2f}%\n({cv:.0f}m)", ha="center", fontsize=7.6)

    plt.tight_layout()
    save_dual_format(fig, "fig3_pareto_sensitivity")


def plot_fig4_cloud_efficiency():
    """Fig 4: COG HTTP range-streaming data reduction & serverless execution latency."""
    sys_path = os.path.join("experiments", "systems_results.json")
    with open(sys_path, "r", encoding="utf-8") as f:
        sys_data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel (a): Full Archive vs. Streamed COG Window (log scale in MB)
    regions = ["Uttarakhand\n(S1 SAR + S2 + DEM)", "Wayanad\n(S1 SAR + S2 + DEM)"]
    full_mb = [
        sys_data["io_efficiency"]["uttarakhand"]["full_archive_mb"],
        sys_data["io_efficiency"]["wayanad"]["full_archive_mb"],
    ]
    stream_mb = [
        sys_data["io_efficiency"]["uttarakhand"]["streamed_cog_mb"],
        sys_data["io_efficiency"]["wayanad"]["streamed_cog_mb"],
    ]
    savings = [
        sys_data["io_efficiency"]["uttarakhand"]["bandwidth_savings_pct"],
        sys_data["io_efficiency"]["wayanad"]["bandwidth_savings_pct"],
    ]

    x = np.arange(len(regions))
    w = 0.34
    b1 = ax1.bar(x - w / 2, full_mb, w, label="Full Multi-Sensor Scene Archive (MB)", color="#94a3b8", edgecolor="#1e293b")
    b2 = ax1.bar(x + w / 2, stream_mb, w, label="HTTP Range-Streamed COG Window (MB)", color="#10b981", edgecolor="#064e3b")

    ax1.set_yscale("log")
    ax1.set_ylim(100, 120000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regions)
    ax1.set_ylabel("Transferred Satellite Payload (MB, Log Scale)")
    ax1.set_title("(a) Cloud-Native COG Range-Request Bandwidth Reduction")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True, facecolor="white")

    for rect, val in zip(b1, full_mb):
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 1.18, f"{val:,.0f} MB", ha="center", fontsize=8)
    for rect, val, sav in zip(b2, stream_mb, savings):
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 1.22, f"{val:,.0f} MB\n(-{sav:.1f}%)", ha="center", fontsize=8, fontweight="bold", color="#047857")

    # Panel (b): Serverless Latency Breakdown (DynamoDB Query, ST-GATv2 MC Inference, Warm CVaR API)
    lat_uk = sys_data["serverless_latency"]["uttarakhand"]
    lat_wy = sys_data["serverless_latency"]["wayanad"]

    stages = ["DynamoDB\nPartition Query", "ST-GATv2\n(20 MC Passes)", "Warm API\nCVaR Routing"]
    uk_ms = [lat_uk["dynamodb_query_ms"], lat_uk["stgat_mc_inference_ms"], lat_uk["warm_mean_ms"]]
    wy_ms = [lat_wy["dynamodb_query_ms"], lat_wy["stgat_mc_inference_ms"], lat_wy["warm_mean_ms"]]

    x2 = np.arange(len(stages))
    b_uk = ax2.bar(x2 - w / 2, uk_ms, w, label="Uttarakhand (978 edges)", color="#0284c7", edgecolor="#0f172a")
    b_wy = ax2.bar(x2 + w / 2, wy_ms, w, label="Wayanad (18,809 edges)", color="#f59e0b", edgecolor="#0f172a")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages)
    ax2.set_ylim(0, max(uk_ms + wy_ms) * 1.28)
    ax2.set_ylabel("Execution Latency (ms)")
    ax2.set_title("(b) Serverless DynamoDB & ST-GATv2 Inference Latency")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    for rect in list(b_uk) + list(b_wy):
        h_val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h_val + 18, f"{h_val:.0f} ms", ha="center", fontsize=7.8)

    plt.tight_layout()
    save_dual_format(fig, "fig4_cloud_efficiency")


if __name__ == "__main__":
    plot_fig1_spatial_corridors()
    plot_fig2_uncertainty_calibration()
    plot_fig3_pareto_sensitivity()
    plot_fig4_cloud_efficiency()
    print("\nAll 4 publication figures generated in paper/figures/!")