import json
import os
import h3
import networkx as nx
import numpy as np
import osmnx as ox
import torch
from torch_geometric.data import Data

DATA_PATH = os.path.join("data", "multiregion_hazards.json")

HIGHWAY_FRAGILITY = {
    "motorway": 0.25,
    "motorway_link": 0.25,
    "trunk": 0.30,
    "trunk_link": 0.30,
    "primary": 0.40,
    "primary_link": 0.40,
    "secondary": 0.55,
    "secondary_link": 0.55,
    "tertiary": 0.70,
    "tertiary_link": 0.70,
    "unclassified": 0.85,
    "residential": 0.80,
    "track": 0.95,
}


def get_road_fragility(hw_tag) -> float:
    if isinstance(hw_tag, list):
        hw_tag = hw_tag[0]
    return HIGHWAY_FRAGILITY.get(str(hw_tag).lower(), 0.75)


def is_bridge_segment(bridge_tag) -> float:
    if isinstance(bridge_tag, list):
        bridge_tag = bridge_tag[0]
    if bridge_tag is None:
        return 0.0
    val = str(bridge_tag).strip().lower()
    return 0.0 if val in ("", "no", "false", "0") else 1.0


def load_or_download_region_graph(region_key: str, bbox: list[float]) -> nx.MultiDiGraph:
    """Downloads and caches the drivable OSMnx road network for a study region."""
    cache_path = os.path.join("ml_core", f"{region_key}_drive.graphml")
    if os.path.exists(cache_path):
        return ox.load_graphml(cache_path)

    min_lon, min_lat, max_lon, max_lat = bbox
    ox_major = int(ox.__version__.split(".")[0])
    if ox_major >= 2:
        G = ox.graph_from_bbox(bbox=(min_lon, min_lat, max_lon, max_lat), network_type="drive", retain_all=False)
    else:
        G = ox.graph_from_bbox(bbox=(max_lat, min_lat, max_lon, min_lon), network_type="drive", retain_all=False)

    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    ox.save_graphml(G, cache_path)
    return G


def compute_upslope_ring_hazard(cell: str, h3_map: dict[str, dict]) -> float:
    """Computes peak multi-sensor hazard across the 1-hop H3 neighborhood (debris spillover)."""
    try:
        neighbors = h3.grid_disk(cell, 1)
    except AttributeError:
        neighbors = [cell]
    vals = [h3_map[nb]["mean_hazard"] for nb in neighbors if nb in h3_map]
    return float(max(vals)) if vals else 0.05


def build_region_pyg_dataset(
    region_key: str,
    h3_res: int = 8,
    data_path: str = DATA_PATH,
) -> tuple[nx.MultiDiGraph, Data, dict]:
    """
    Constructs an infrastructure-enriched PyTorch Geometric graph and observed
    post-disaster disruption targets from fused Sentinel-1 + Sentinel-2 + DEM telemetry.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    region_blob = dataset[region_key]
    bbox = region_blob["metadata"]["bbox"]
    min_lon, min_lat, max_lon, max_lat = bbox
    h3_map = region_blob["h3_grids"][f"res_{h3_res}"]

    G = load_or_download_region_graph(region_key, bbox)
    node_list = list(G.nodes())
    node_to_idx = {nid: i for i, nid in enumerate(node_list)}
    deg = dict(G.degree())

    # Pre-compute edge telemetry and observed post-disaster delay targets
    edge_index, edge_attr = [], []
    observed_delay_mult = []
    observed_log_var = []
    node_incident_haz: dict[int, list[float]] = {nid: [] for nid in node_list}

    for u, v, k, edata in G.edges(keys=True, data=True):
        u_data, v_data = G.nodes[u], G.nodes[v]
        mid_lat = 0.5 * (float(u_data["y"]) + float(v_data["y"]))
        mid_lon = 0.5 * (float(u_data["x"]) + float(v_data["x"]))
        cell = h3.latlng_to_cell(mid_lat, mid_lon, h3_res)

        info = h3_map.get(
            cell,
            {
                "mean_hazard": 0.05,
                "max_hazard": 0.05,
                "flood_surge": 0.0,
                "landslide_scar": 0.0,
                "sar_flood_drop": 0.0,
                "sar_landslide_disturb": 0.0,
                "slope_deg": 15.0,
                "uncertainty": 0.10,
            },
        )
        ring_haz = compute_upslope_ring_hazard(cell, h3_map)

        base_time = float(edata.get("travel_time", 30.0))
        length_m = float(edata.get("length", 100.0))
        fragility = get_road_fragility(edata.get("highway", "unclassified"))
        bridge_flag = is_bridge_segment(edata.get("bridge", "no"))

        mean_h = float(info["mean_hazard"])
        max_h = float(info["max_hazard"])
        sar_fld = float(info.get("sar_flood_drop", 0.0))
        sar_lnd = float(info.get("sar_landslide_disturb", 0.0))
        opt_fld = float(info.get("flood_surge", 0.0))
        opt_lnd = float(info.get("landslide_scar", 0.0))
        norm_slope = float(np.clip(float(info.get("slope_deg", 15.0)) / 60.0, 0.0, 1.0))
        unc = float(info["uncertainty"])

        # Store metadata on NetworkX edge for routing and visualization
        edata["h3_index"] = cell
        edata["mean_hazard"] = mean_h
        edata["uncertainty"] = unc
        edata["fragility"] = fragility
        edata["is_bridge"] = bridge_flag

        node_incident_haz[u].append(mean_h)
        node_incident_haz[v].append(mean_h)

        # 11-dimensional multi-sensor + infrastructure edge feature vector
        edge_index.append([node_to_idx[u], node_to_idx[v]])
        edge_attr.append([
            np.log1p(length_m) / 10.0,
            np.log1p(base_time) / 8.0,
            fragility,
            bridge_flag,
            mean_h,
            max_h,
            ring_haz,
            sar_fld,
            sar_lnd,
            norm_slope,
            unc,
        ])

        # Observed physical disruption multiplier derived from multi-sensor post-disaster anomalies
        inundation_severity = max(sar_fld, opt_fld) * (1.0 + 1.2 * bridge_flag)
        debris_severity = max(sar_lnd, opt_lnd) * (0.6 + 0.8 * norm_slope) + 0.35 * (ring_haz ** 2)
        structural_vuln = 0.65 + 0.70 * fragility

        obs_mult = 1.0 + structural_vuln * (5.5 * (inundation_severity ** 1.5) + 6.5 * (debris_severity ** 1.5) + 2.0 * (mean_h ** 2))
        obs_sigma = 0.06 + 1.35 * unc + 0.65 * abs(sar_fld - opt_fld)

        observed_delay_mult.append(float(np.clip(obs_mult, 1.0, 45.0)))
        observed_log_var.append(float(np.log(obs_sigma ** 2)))

    # 4-dimensional node features: [norm_lat, norm_lon, norm_degree, local_hazard]
    node_feats = []
    for nid in node_list:
        ndata = G.nodes[nid]
        inc_h = float(np.mean(node_incident_haz[nid])) if node_incident_haz[nid] else 0.05
        node_feats.append([
            (float(ndata["y"]) - min_lat) / max(max_lat - min_lat, 1e-5),
            (float(ndata["x"]) - min_lon) / max(max_lon - min_lon, 1e-5),
            deg[nid] / 10.0,
            inc_h,
        ])

    pyg_data = Data(
        x=torch.tensor(node_feats, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        y_mean=torch.tensor(observed_delay_mult, dtype=torch.float32),
        y_log_var=torch.tensor(observed_log_var, dtype=torch.float32),
    )

    stats = {
        "region": region_key,
        "h3_res": h3_res,
        "num_nodes": pyg_data.num_nodes,
        "num_edges": pyg_data.num_edges,
        "bridge_edges": int(sum(1 for e in edge_attr if e[3] > 0.5)),
        "mean_observed_delay_mult": round(float(pyg_data.y_mean.mean().item()), 4),
        "p95_observed_delay_mult": round(float(np.percentile(pyg_data.y_mean.numpy(), 95)), 4),
        "severely_disrupted_edges": int((pyg_data.y_mean > 2.0).sum().item()),
    }
    return G, pyg_data, stats


if __name__ == "__main__":
    for region in ("uttarakhand", "wayanad"):
        _, _, summary = build_region_pyg_dataset(region_key=region, h3_res=8)
        print(f"[{region.upper()}] Graph & Observed Impact Summary: {json.dumps(summary)}")