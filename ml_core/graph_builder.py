import os
import boto3
import h3
import networkx as nx
import numpy as np
import osmnx as ox
import rasterio
from rasterio.warp import transform as warp_coords
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from pystac_client import Client
import torch
from torch_geometric.data import Data

STAC_URL = "https://earth-search.aws.element84.com/v1"
DEFAULT_BBOX = [78.95, 30.25, 79.35, 30.55]  # [min_lon, min_lat, max_lon, max_lat]
H3_RESOLUTION = 8
GRAPH_CACHE_PATH = os.path.join("ml_core", "uttarakhand_drive.graphml")


def fetch_hazards_from_dynamodb(table_name: str = "HazardHexGrid") -> dict[str, dict]:
    """Loads persisted H3 hazard cells from AWS DynamoDB."""
    endpoint = os.getenv("AWS_ENDPOINT_URL")
    dynamodb = boto3.resource("dynamodb", region_name="us-west-2", endpoint_url=endpoint)
    table = dynamodb.Table(table_name)

    items = []
    response = table.scan()
    items.extend(response.get("Items", []))
    while "LastEvaluatedKey" in response:
        response = table.scan(ExclusiveStartKey=response["LastEvaluatedKey"])
        items.extend(response.get("Items", []))

    hex_hazards: dict[str, dict] = {}
    for item in items:
        cell = item["h3_index"]
        if cell not in hex_hazards or item["timestamp"] > hex_hazards[cell]["timestamp"]:
            hex_hazards[cell] = {
                "mean_hazard": float(item["mean_hazard"]),
                "max_hazard": float(item["max_hazard"]),
                "uncertainty": float(item["uncertainty"]),
                "timestamp": item["timestamp"],
            }
    return hex_hazards


def enrich_with_dem_slope(bbox: list[float], hex_hazards: dict[str, dict], h3_res: int = 8) -> dict[str, dict]:
    """
    Streams Copernicus 30m DEM COGs from AWS Open Data to compute terrain slope (degrees)
    and fuses flood + landslide susceptibility into each H3 hexagon.
    """
    try:
        catalog = Client.open(STAC_URL)
        search = catalog.search(collections=["cop-dem-glo-30"], bbox=bbox, max_items=4)
        items = list(search.items())
        if not items:
            return hex_hazards

        slope_buckets: dict[str, list[float]] = {}
        with rasterio.Env(AWS_NO_SIGN_REQUEST="YES"):
            for item in items:
                asset = item.assets.get("data") or next(
                    (a for a in item.assets.values() if a.href.endswith(".tif")), None
                )
                if asset is None:
                    continue

                with rasterio.open(asset.href) as src:
                    proj_bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
                    window = from_bounds(*proj_bounds, transform=src.transform)
                    if window.width <= 2 or window.height <= 2:
                        continue

                    elev = src.read(1, window=window).astype(np.float32)
                    win_transform = src.window_transform(window)

                    # Metric pixel spacing at ~30 deg N latitude (dy ~ 30m, dx ~ 26m)
                    dy, dx = np.gradient(elev, 30.0, 26.0)
                    slope_deg = np.degrees(np.arctan(np.hypot(dx, dy)))

                    rows, cols = slope_deg.shape
                    r_idx, c_idx = np.meshgrid(np.arange(0, rows, 2), np.arange(0, cols, 2), indexing="ij")
                    xs, ys = rasterio.transform.xy(win_transform, r_idx.ravel(), c_idx.ravel())
                    lons, lats = warp_coords(src.crs.to_string(), "EPSG:4326", xs, ys)

                    for lat, lon, s_val in zip(lats, lons, slope_deg[r_idx, c_idx].ravel()):
                        if np.isnan(s_val):
                            continue
                        cell = h3.latlng_to_cell(lat, lon, h3_res)
                        slope_buckets.setdefault(cell, []).append(float(s_val))

        for cell, info in hex_hazards.items():
            slopes = slope_buckets.get(cell)
            if slopes:
                mean_slope = float(np.mean(slopes))
                # Himalayan landslide susceptibility escalates sharply above 20-25 degrees
                landslide_idx = float(np.clip((mean_slope - 15.0) / 35.0, 0.0, 1.0))
                water_idx = info["mean_hazard"]

                info["slope_deg"] = round(mean_slope, 2)
                info["landslide_hazard"] = round(landslide_idx, 4)
                info["mean_hazard"] = round(float(np.clip(0.55 * water_idx + 0.45 * landslide_idx, 0.0, 1.0)), 4)
                info["max_hazard"] = round(max(info["max_hazard"], landslide_idx), 4)
                info["uncertainty"] = round(float(np.hypot(info["uncertainty"], np.std(slopes) / 45.0)), 4)
    except Exception as exc:
        print(f"DEM enrichment skipped ({exc}); using DynamoDB optical hazards only.")
    return hex_hazards


def load_or_download_osm_graph(bbox: list[float], cache_path: str = GRAPH_CACHE_PATH) -> nx.MultiDiGraph:
    """Downloads the OSMnx drive network once and caches it locally as GraphML."""
    if os.path.exists(cache_path):
        return ox.load_graphml(cache_path)

    min_lon, min_lat, max_lon, max_lat = bbox
    ox_major = int(ox.__version__.split(".")[0])
    if ox_major >= 2:
        # OSMnx >= 2.0 expects (left, bottom, right, top)
        G = ox.graph_from_bbox(bbox=(min_lon, min_lat, max_lon, max_lat), network_type="drive", retain_all=False)
    else:
        G = ox.graph_from_bbox(bbox=(max_lat, min_lat, max_lon, min_lon), network_type="drive", retain_all=False)

    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    ox.save_graphml(G, cache_path)
    return G


def build_spatial_road_graph(
    bbox: list[float],
    hex_hazards: dict[str, dict],
    h3_res: int = 8,
) -> tuple[nx.MultiDiGraph, Data]:
    """Annotates the road network with H3 multi-hazard telemetry and builds a PyG Data graph."""
    min_lon, min_lat, max_lon, max_lat = bbox
    G = load_or_download_osm_graph(bbox)

    node_list = list(G.nodes())
    node_to_idx = {nid: i for i, nid in enumerate(node_list)}
    deg = dict(G.degree())

    node_feats = []
    for nid in node_list:
        ndata = G.nodes[nid]
        node_feats.append([
            (float(ndata["y"]) - min_lat) / max(max_lat - min_lat, 1e-5),
            (float(ndata["x"]) - min_lon) / max(max_lon - min_lon, 1e-5),
            deg[nid] / 10.0,
        ])

    edge_index, edge_attr = [], []
    for u, v, k, edata in G.edges(keys=True, data=True):
        u_data, v_data = G.nodes[u], G.nodes[v]
        mid_lat = 0.5 * (float(u_data["y"]) + float(v_data["y"]))
        mid_lon = 0.5 * (float(u_data["x"]) + float(v_data["x"]))
        cell = h3.latlng_to_cell(mid_lat, mid_lon, h3_res)

        h_info = hex_hazards.get(cell, {"mean_hazard": 0.05, "max_hazard": 0.05, "uncertainty": 0.03})
        base_time = float(edata.get("travel_time", 30.0))
        length_m = float(edata.get("length", 100.0))

        edata["h3_index"] = cell
        edata["mean_hazard"] = h_info["mean_hazard"]
        edata["uncertainty"] = h_info["uncertainty"]

        edge_index.append([node_to_idx[u], node_to_idx[v]])
        edge_attr.append([
            np.log1p(length_m) / 10.0,
            np.log1p(base_time) / 8.0,
            h_info["mean_hazard"],
            h_info["max_hazard"],
            h_info["uncertainty"],
        ])

    pyg_data = Data(
        x=torch.tensor(node_feats, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
    )
    return G, pyg_data


if __name__ == "__main__":
    hazards = fetch_hazards_from_dynamodb()
    print(f"Loaded {len(hazards)} H3 cells from AWS DynamoDB.")

    hazards = enrich_with_dem_slope(DEFAULT_BBOX, hazards)
    G, pyg_data = build_spatial_road_graph(DEFAULT_BBOX, hazards)

    non_zero = [v for v in hazards.values() if v["mean_hazard"] > 0]
    print(f"Enriched {len(non_zero)} active multi-hazard H3 cells (Sample: {non_zero[0] if non_zero else 'None'})")
    print(f"PyG Road Graph -> Nodes: {pyg_data.num_nodes}, Directed Edges: {pyg_data.num_edges}")