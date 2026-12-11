import json
import os
import time
import networkx as nx
import numpy as np
import torch
from ml_core.multiregion_graph import build_region_pyg_dataset
from ml_core.st_gat_v2 import HeteroscedasticSTGAT
from ml_core.train_transfer import CKPT_DIR
from routing.cvar_router import compute_cvar

SENS_JSON_PATH = os.path.join("experiments", "sensitivity_results.json")
SENS_TEX_PATH = os.path.join("experiments", "sensitivity_table.tex")


def sample_connected_od_pairs(G: nx.MultiDiGraph, n_pairs: int = 25, seed: int = 42) -> list[tuple[int, int]]:
    """Samples multi-hop origin-destination pairs (15-60 edges) inside the largest strongly connected component."""
    rng = np.random.default_rng(seed)
    largest_scc = sorted(max(nx.strongly_connected_components(G), key=len))
    sources = rng.choice(largest_scc, size=min(n_pairs * 3, len(largest_scc)), replace=False)

    od_pairs = []
    for src in sources:
        lengths = nx.single_source_shortest_path_length(G, int(src), cutoff=60)
        candidates = [dst for dst, hops in lengths.items() if 15 <= hops <= 60]
        if candidates:
            dst = int(rng.choice(candidates))
            od_pairs.append((int(src), dst))
            if len(od_pairs) >= n_pairs:
                break
    return od_pairs


def build_heavy_tailed_scenarios(
    G: nx.MultiDiGraph,
    pred_mu: np.ndarray,
    pred_std: np.ndarray,
    severity_scale: float = 1.6,
    n_scenarios: int = 200,
    seed: int = 77,
) -> tuple[np.ndarray, dict]:
    """Generates heavy-tailed post-disaster edge delay multiplier scenarios grounded in ST-GAT predictions."""
    rng = np.random.default_rng(seed)
    n_edges = G.number_of_edges()
    sim_mult = np.ones((n_edges, n_scenarios), dtype=np.float64)
    edge_lookup = {}

    for idx, (u, v, k, edata) in enumerate(G.edges(keys=True, data=True)):
        edge_lookup[(u, v, k)] = idx
        haz = min(float(edata.get("mean_hazard", 0.0)) * severity_scale, 1.0)
        sigma = float(pred_std[idx]) * severity_scale
        mu = float(pred_mu[idx]) * (1.0 + 4.0 * (haz ** 2))

        continuous = rng.normal(mu, sigma, size=n_scenarios)
        washout_prob = float(np.clip(0.45 * (haz ** 2) + 0.25 * (sigma ** 2), 0.001, 0.45))
        shocks = rng.binomial(1, washout_prob, size=n_scenarios) * rng.uniform(5.0, 12.0, size=n_scenarios)
        sim_mult[idx] = np.clip(continuous + shocks, 1.0, 50.0)

    return sim_mult, edge_lookup


def evaluate_policy_on_scenarios(
    G: nx.MultiDiGraph,
    od_pairs: list[tuple[int, int]],
    sim_mult: np.ndarray,
    edge_lookup: dict,
    lambda_risk: float,
    alpha: float = 0.90,
    blockage_thresh: float = 6.5,
) -> dict:
    """Computes edge risk weights for (lambda_risk, alpha) and evaluates all OD pairs on out-of-sample scenarios."""
    exp_vec = np.mean(sim_mult, axis=1)
    var_q = np.quantile(sim_mult, alpha, axis=1)
    cvar_vec = np.array([
        float(np.mean(sim_mult[i, sim_mult[i] >= var_q[i]])) for i in range(sim_mult.shape[0])
    ])

    for idx, (u, v, k, edata) in enumerate(G.edges(keys=True, data=True)):
        base_t = float(edata.get("travel_time", 30.0))
        exp_t = base_t * float(exp_vec[idx])
        cvar_t = base_t * float(cvar_vec[idx])
        edata["sens_weight"] = exp_t + lambda_risk * (cvar_t - exp_t)

    all_times = []
    survived = 0
    total_missions = len(od_pairs) * sim_mult.shape[1]

    for orig, dest in od_pairs:
        nodes = nx.shortest_path(G, orig, dest, weight="sens_weight")
        edge_ids, base_ts = [], []
        for u, v in zip(nodes[:-1], nodes[1:]):
            ed = G.get_edge_data(u, v)
            best_k = min(ed.keys(), key=lambda key: ed[key]["sens_weight"])
            edge_ids.append(edge_lookup[(u, v, best_k)])
            base_ts.append(float(ed[best_k].get("travel_time", 30.0)))

        route_mult = sim_mult[edge_ids, :]
        mission_min = np.sum(np.array(base_ts)[:, None] * route_mult, axis=0) / 60.0
        all_times.extend(mission_min.tolist())
        survived += int(np.sum(np.max(route_mult, axis=0) < blockage_thresh))

    arr = np.array(all_times)
    return {
        "lambda": lambda_risk,
        "alpha": alpha,
        "survival_rate_pct": round((survived / total_missions) * 100.0, 2),
        "mean_evac_min": round(float(np.mean(arr)), 2),
        "cvar_90_min": round(compute_cvar(arr, alpha=0.90), 2),
        "p95_tail_min": round(float(np.percentile(arr, 95)), 2),
    }


def export_sensitivity_latex(h3_sens: list[dict], out_path: str):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{H3 Spatial Indexing Resolution Sensitivity on Uttarakhand Network}",
        r"\label{tab:h3_sensitivity}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{H3 Resolution} & \textbf{Cells} & \textbf{Latency (ms)} $\downarrow$ & \textbf{Mean Time (m)} $\downarrow$ & \textbf{$\text{CVaR}_{0.90}$ (m)} $\downarrow$ \\",
        r"\midrule",
    ]
    for row in h3_sens:
        lines.append(
            f"$r = {row['h3_res']}$ ($\\approx {row['cell_area_km2']}\\,\\text{{km}}^2$) & "
            f"{row['num_h3_cells']} & {row['pipeline_latency_ms']:.1f} & "
            f"{row['mean_evac_min']:.1f} & {row['cvar_90_min']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_all_sensitivity_sweeps():
    stgat = HeteroscedasticSTGAT(node_in_dim=4, edge_in_dim=11, hidden_dim=48, heads=4, dropout=0.20)
    stgat.load_state_dict(torch.load(os.path.join(CKPT_DIR, "stgat_uk_trained.pt"), weights_only=True))

    pareto_results = {}
    for region in ("uttarakhand", "wayanad"):
        print(f"\n=== Pareto Risk-Aversion Sweep (lambda): {region.upper()} ===")
        G, pyg_data, _ = build_region_pyg_dataset(region, h3_res=8)
        mu, tot_std, _, _ = stgat.predict_decomposed(pyg_data, mc_samples=20)
        od_pairs = sample_connected_od_pairs(G, n_pairs=25, seed=42)
        sim_mult, edge_lookup = build_heavy_tailed_scenarios(G, mu.numpy(), tot_std.numpy(), seed=77)

        region_curve = []
        for lam in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
            metrics = evaluate_policy_on_scenarios(G, od_pairs, sim_mult, edge_lookup, lambda_risk=lam, alpha=0.90)
            region_curve.append(metrics)
            print(f"  lambda={lam:3.1f} -> {json.dumps(metrics)}")
        pareto_results[region] = region_curve

    # Quantile alpha sensitivity on Uttarakhand at lambda=2.5
    print("\n=== CVaR Confidence Quantile Sweep (alpha): UTTARAKHAND ===")
    G_uk, pyg_uk, _ = build_region_pyg_dataset("uttarakhand", h3_res=8)
    mu_uk, std_uk, _, _ = stgat.predict_decomposed(pyg_uk, mc_samples=20)
    od_uk = sample_connected_od_pairs(G_uk, n_pairs=25, seed=42)
    sim_uk, lookup_uk = build_heavy_tailed_scenarios(G_uk, mu_uk.numpy(), std_uk.numpy(), seed=77)

    alpha_results = []
    for alpha_val in (0.80, 0.90, 0.95):
        m = evaluate_policy_on_scenarios(G_uk, od_uk, sim_uk, lookup_uk, lambda_risk=2.5, alpha=alpha_val)
        alpha_results.append(m)
        print(f"  alpha={alpha_val:4.2f} -> {json.dumps(m)}")

    # H3 Resolution sensitivity (r = 7, 8, 9) on Uttarakhand
    print("\n=== H3 Spatial Resolution Sweep (r = 7, 8, 9): UTTARAKHAND ===")
    area_map = {7: 5.16, 8: 0.74, 9: 0.11}
    h3_results = []
    for res in (7, 8, 9):
        t0 = time.perf_counter()
        G_r, pyg_r, _ = build_region_pyg_dataset("uttarakhand", h3_res=res)
        mu_r, std_r, _, _ = stgat.predict_decomposed(pyg_r, mc_samples=20)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        sim_r, lookup_r = build_heavy_tailed_scenarios(G_r, mu_r.numpy(), std_r.numpy(), seed=77)
        m = evaluate_policy_on_scenarios(G_r, od_uk, sim_r, lookup_r, lambda_risk=2.5, alpha=0.90)
        unique_cells = len({edata.get("h3_index") for _, _, _, edata in G_r.edges(keys=True, data=True)})
        entry = {
            "h3_res": res,
            "cell_area_km2": area_map[res],
            "num_h3_cells": unique_cells,
            "pipeline_latency_ms": round(lat_ms, 2),
            "survival_rate_pct": m["survival_rate_pct"],
            "mean_evac_min": m["mean_evac_min"],
            "cvar_90_min": m["cvar_90_min"],
        }
        h3_results.append(entry)
        print(f"  H3 r={res} -> {json.dumps(entry)}")

    payload = {
        "pareto_lambda_sweep": pareto_results,
        "quantile_alpha_sweep": alpha_results,
        "h3_resolution_sweep": h3_results,
    }
    with open(SENS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    export_sensitivity_latex(h3_results, SENS_TEX_PATH)
    print(f"\nSaved sensitivity results to {SENS_JSON_PATH} and {SENS_TEX_PATH}")


if __name__ == "__main__":
    run_all_sensitivity_sweeps()