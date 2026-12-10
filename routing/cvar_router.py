import json
import os
import networkx as nx
import numpy as np
import osmnx as ox
import torch
from ml_core.graph_builder import (
    DEFAULT_BBOX,
    build_spatial_road_graph,
    enrich_with_dem_slope,
    fetch_hazards_from_dynamodb,
)
from ml_core.st_gat_model import UncertaintySTGAT

WEIGHTS_PATH = os.path.join("ml_core", "stgat_weights.pt")


def compute_cvar(samples: np.ndarray, alpha: float = 0.90) -> float:
    """Computes Conditional Value-at-Risk (expected tail delay) at quantile alpha."""
    var_threshold = np.quantile(samples, alpha)
    tail_losses = samples[samples >= var_threshold]
    return float(np.mean(tail_losses)) if len(tail_losses) > 0 else float(var_threshold)


def annotate_graph_risk(
    G: nx.MultiDiGraph,
    delay_means: np.ndarray,
    delay_stds: np.ndarray,
    lambda_risk: float = 2.0,
    severity_scale: float = 1.0,
    alpha: float = 0.90,
    n_scenarios: int = 100,
    seed: int = 42,
) -> nx.MultiDiGraph:
    """Annotates each edge with E[T_e] + lambda * (CVaR_alpha(T_e) - E[T_e])."""
    rng = np.random.default_rng(seed)
    for idx, (u, v, k, edata) in enumerate(G.edges(keys=True, data=True)):
        base_t = float(edata.get("travel_time", 30.0))
        mu = float(delay_means[idx])
        sigma = (float(delay_stds[idx]) + float(edata.get("uncertainty", 0.02))) * severity_scale

        scaled_haz = min(float(edata.get("mean_hazard", 0.0)) * severity_scale, 1.0)
        hazard_penalty = 1.0 + 18.0 * (scaled_haz ** 2)
        scenario_multipliers = np.clip(
            rng.normal(mu * hazard_penalty, sigma * 1.5, size=n_scenarios), 1.0, 60.0
        )
        scenario_times = base_t * scenario_multipliers

        exp_t = float(np.mean(scenario_times))
        cvar_t = compute_cvar(scenario_times, alpha=alpha)

        edata["expected_time"] = exp_t
        edata["cvar_time"] = cvar_t
        edata["risk_weight"] = exp_t + lambda_risk * (cvar_t - exp_t)
    return G


def select_connected_od_pair(
    G: nx.MultiDiGraph,
    origin_latlon: tuple[float, float],
    dest_latlon: tuple[float, float],
) -> tuple[int, int]:
    """Snaps origin/destination to the largest strongly connected component of G."""
    largest_scc = max(nx.strongly_connected_components(G), key=len)
    G_scc = G.subgraph(largest_scc)
    orig_node = ox.distance.nearest_nodes(G_scc, X=origin_latlon[1], Y=origin_latlon[0])
    dest_node = ox.distance.nearest_nodes(G_scc, X=dest_latlon[1], Y=dest_latlon[0])
    return orig_node, dest_node


def find_optimal_routes(
    G: nx.MultiDiGraph,
    origin_latlon: tuple[float, float],
    dest_latlon: tuple[float, float],
) -> dict:
    """Compares Baseline Dijkstra vs. Uncertainty-Aware CVaR Safe Route."""
    orig_node, dest_node = select_connected_od_pair(G, origin_latlon, dest_latlon)

    baseline_nodes = nx.shortest_path(G, orig_node, dest_node, weight="travel_time")
    safe_nodes = nx.shortest_path(G, orig_node, dest_node, weight="risk_weight")

    def summarize_path(nodes: list[int], weight_key: str) -> dict:
        coords = [[float(G.nodes[n]["x"]), float(G.nodes[n]["y"])] for n in nodes]
        total_base, total_exp, total_cvar, max_haz, sum_haz = 0.0, 0.0, 0.0, 0.0, 0.0
        for u, v in zip(nodes[:-1], nodes[1:]):
            edge_dict = G.get_edge_data(u, v)
            best_edge = min(edge_dict.values(), key=lambda d: d.get(weight_key, 1e9))
            total_base += float(best_edge.get("travel_time", 0.0))
            total_exp += float(best_edge.get("expected_time", 0.0))
            total_cvar += float(best_edge.get("cvar_time", 0.0))
            h_val = float(best_edge.get("mean_hazard", 0.0))
            max_haz = max(max_haz, h_val)
            sum_haz += h_val
        n_segs = max(len(nodes) - 1, 1)
        return {
            "num_segments": len(nodes) - 1,
            "coordinates": coords,
            "nominal_time_sec": round(total_base, 1),
            "expected_disaster_time_sec": round(total_exp, 1),
            "cvar_90_time_sec": round(total_cvar, 1),
            "mean_segment_hazard": round(sum_haz / n_segs, 3),
            "peak_segment_hazard": round(max_haz, 3),
        }

    return {
        "origin_coords": [float(G.nodes[orig_node]["x"]), float(G.nodes[orig_node]["y"])],
        "dest_coords": [float(G.nodes[dest_node]["x"]), float(G.nodes[dest_node]["y"])],
        "baseline_dijkstra": summarize_path(baseline_nodes, "travel_time"),
        "cvar_stgat_route": summarize_path(safe_nodes, "risk_weight"),
    }


if __name__ == "__main__":
    torch.manual_seed(42)
    hazards = enrich_with_dem_slope(DEFAULT_BBOX, fetch_hazards_from_dynamodb())
    G, pyg_data = build_spatial_road_graph(DEFAULT_BBOX, hazards)

    model = UncertaintySTGAT()
    if os.path.exists(WEIGHTS_PATH):
        model.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))

    means, stds = model.predict_with_uncertainty(pyg_data, mc_samples=15)
    G = annotate_graph_risk(G, means.numpy(), stds.numpy(), lambda_risk=2.5, severity_scale=1.5)

    routes = find_optimal_routes(G, origin_latlon=(30.285, 78.985), dest_latlon=(30.460, 79.250))
    for key in ("baseline_dijkstra", "cvar_stgat_route"):
        stats = {k: v for k, v in routes[key].items() if k != "coordinates"}
        print(f"{key}: {json.dumps(stats)}")