import json
import os
import time
import h3
import networkx as nx
import numpy as np
import torch
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ingestion.dynamodb_sync import query_region_hazards
from ml_core.multiregion_graph import DATA_PATH, build_region_pyg_dataset
from ml_core.st_gat_v2 import HeteroscedasticSTGAT
from ml_core.train_transfer import CKPT_DIR
from routing.cvar_router import compute_cvar

try:
    from mangum import Mangum
except ImportError:
    Mangum = None

app = FastAPI(title="Cloud-Native Multi-Sensor Disaster SDSS")

REGION_DEFAULTS = {
    "uttarakhand": {
        "label": "Uttarakhand (2023 Himalayan Floods)",
        "center": [79.13, 30.38],
        "zoom": 10.3,
        "orig": (30.285, 78.985),
        "dest": (30.460, 79.250),
    },
    "wayanad": {
        "label": "Wayanad (2024 Western Ghats Landslides)",
        "center": [76.13, 11.53],
        "zoom": 11.0,
        "orig": (11.465, 76.040),
        "dest": (11.610, 76.220),
    },
}

# Warm-container cache across Lambda / Uvicorn requests
_REGION_CACHE: dict[str, dict] = {}
_MODEL: HeteroscedasticSTGAT | None = None


def get_stgat_model() -> HeteroscedasticSTGAT:
    global _MODEL
    if _MODEL is None:
        model = HeteroscedasticSTGAT(node_in_dim=4, edge_in_dim=11, hidden_dim=48, heads=4, dropout=0.20)
        ckpt_path = os.path.join(CKPT_DIR, "stgat_uk_trained.pt")
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        _MODEL = model
    return _MODEL


def load_region_context(region: str) -> dict:
    """Loads graph, AWS DynamoDB H3 partition, and MC-Dropout ST-GAT predictions into warm memory."""
    if region in _REGION_CACHE:
        return _REGION_CACHE[region]

    t0 = time.perf_counter()
    # Query live AWS DynamoDB partition (falls back to local JSON if offline)
    try:
        t_db0 = time.perf_counter()
        h3_hazards = query_region_hazards(region)
        db_ms = (time.perf_counter() - t_db0) * 1000.0
        source_tag = "AWS DynamoDB (MultiRegionHazardGrid)"
    except Exception:
        t_db0 = time.perf_counter()
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            h3_hazards = json.load(f)[region]["h3_grids"]["res_8"]
        db_ms = (time.perf_counter() - t_db0) * 1000.0
        source_tag = "Local STAC/COG Cache"

    G, pyg_data, _ = build_region_pyg_dataset(region_key=region, h3_res=8)
    model = get_stgat_model()

    t_gnn0 = time.perf_counter()
    pred_mu, total_std, epi_std, ale_std = model.predict_decomposed(pyg_data, mc_samples=20)
    gnn_ms = (time.perf_counter() - t_gnn0) * 1000.0

    # Precompute Largest Strongly Connected Component node coordinates for fast snapping
    scc_nodes = sorted(max(nx.strongly_connected_components(G), key=len))
    scc_coords = np.array([[float(G.nodes[n]["y"]), float(G.nodes[n]["x"])] for n in scc_nodes])

    # Pre-build H3 GeoJSON feature collection
    features = []
    for cell, info in h3_hazards.items():
        boundary = h3.cell_to_boundary(cell)
        coords = [[lon, lat] for lat, lon in boundary]
        coords.append(coords[0])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [coords]},
            "properties": {
                "h3_index": cell,
                "mean_hazard": float(info.get("mean_hazard", 0.0)),
                "sar_flood_drop": float(info.get("sar_flood_drop", 0.0)),
                "sar_landslide_disturb": float(info.get("sar_landslide_disturb", 0.0)),
                "uncertainty": float(info.get("uncertainty", 0.0)),
                "slope_deg": float(info.get("slope_deg", 0.0)),
            },
        })

    ctx = {
        "G": G,
        "scc_nodes": scc_nodes,
        "scc_coords": scc_coords,
        "pred_mu": pred_mu.numpy(),
        "total_std": total_std.numpy(),
        "epi_std": epi_std.numpy(),
        "ale_std": ale_std.numpy(),
        "hazard_geojson": {"type": "FeatureCollection", "features": features},
        "cold_init_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "dynamodb_query_ms": round(db_ms, 2),
        "stgat_inference_ms": round(gnn_ms, 2),
        "telemetry_source": source_tag,
    }
    _REGION_CACHE[region] = ctx
    return ctx


def snap_to_scc(ctx: dict, lat: float, lon: float) -> int:
    dists = np.hypot(ctx["scc_coords"][:, 0] - lat, ctx["scc_coords"][:, 1] - lon)
    return int(ctx["scc_nodes"][int(np.argmin(dists))])


def evaluate_and_route(
    ctx: dict,
    orig_lat: float,
    orig_lon: float,
    dest_lat: float,
    dest_lon: float,
    lambda_risk: float,
    severity_scale: float,
) -> dict:
    G: nx.MultiDiGraph = ctx["G"]
    rng = np.random.default_rng(42)
    n_scenarios = 120

    for idx, (u, v, k, edata) in enumerate(G.edges(keys=True, data=True)):
        base_t = float(edata.get("travel_time", 30.0))
        haz = min(float(edata.get("mean_hazard", 0.0)) * severity_scale, 1.0)
        sigma = float(ctx["total_std"][idx]) * severity_scale
        mu = float(ctx["pred_mu"][idx]) * (1.0 + 4.0 * (haz ** 2))

        continuous = rng.normal(mu, sigma, size=n_scenarios)
        washout_prob = float(np.clip(0.45 * (haz ** 2) + 0.25 * (sigma ** 2), 0.001, 0.45))
        shocks = rng.binomial(1, washout_prob, size=n_scenarios) * rng.uniform(5.0, 12.0, size=n_scenarios)
        times = base_t * np.clip(continuous + shocks, 1.0, 50.0)

        exp_t = float(np.mean(times))
        cvar_t = compute_cvar(times, alpha=0.90)
        edata["expected_time"] = exp_t
        edata["cvar_time"] = cvar_t
        edata["risk_weight"] = exp_t + lambda_risk * (cvar_t - exp_t)
        edata["epistemic_std"] = float(ctx["epi_std"][idx])

    orig_node = snap_to_scc(ctx, orig_lat, orig_lon)
    dest_node = snap_to_scc(ctx, dest_lat, dest_lon)

    path_dijk = nx.shortest_path(G, orig_node, dest_node, weight="travel_time")
    path_cvar = nx.shortest_path(G, orig_node, dest_node, weight="risk_weight")

    def summarize(nodes: list[int], w_col: str) -> dict:
        coords = [[float(G.nodes[n]["x"]), float(G.nodes[n]["y"])] for n in nodes]
        nom_s, exp_s, cvar_s, peak_h, epi_list = 0.0, 0.0, 0.0, 0.0, []
        for u, v in zip(nodes[:-1], nodes[1:]):
            ed = G.get_edge_data(u, v)
            best_k = min(ed.keys(), key=lambda key: ed[key][w_col])
            e = ed[best_k]
            nom_s += float(e.get("travel_time", 0.0))
            exp_s += float(e.get("expected_time", 0.0))
            cvar_s += float(e.get("cvar_time", 0.0))
            peak_h = max(peak_h, float(e.get("mean_hazard", 0.0)))
            epi_list.append(float(e.get("epistemic_std", 0.0)))
        return {
            "num_segments": len(nodes) - 1,
            "nominal_time_sec": round(nom_s, 1),
            "expected_disaster_time_sec": round(exp_s, 1),
            "cvar_90_time_sec": round(cvar_s, 1),
            "peak_segment_hazard": round(peak_h, 3),
            "mean_epistemic_std": round(float(np.mean(epi_list)) if epi_list else 0.0, 3),
            "coordinates": coords,
        }

    return {
        "origin_coords": [float(G.nodes[orig_node]["x"]), float(G.nodes[orig_node]["y"])],
        "dest_coords": [float(G.nodes[dest_node]["x"]), float(G.nodes[dest_node]["y"])],
        "baseline_dijkstra": summarize(path_dijk, "travel_time"),
        "cvar_stgat_route": summarize(path_cvar, "risk_weight"),
    }


@app.get("/api/telemetry")
def get_telemetry(
    region: str = Query("uttarakhand"),
    lambda_risk: float = Query(2.0, ge=0.0, le=5.0),
    severity: float = Query(1.4, ge=0.8, le=2.6),
    orig_lat: float | None = Query(None),
    orig_lon: float | None = Query(None),
    dest_lat: float | None = Query(None),
    dest_lon: float | None = Query(None),
):
    t_req0 = time.perf_counter()
    reg_key = region if region in REGION_DEFAULTS else "uttarakhand"
    defaults = REGION_DEFAULTS[reg_key]

    o_lat = orig_lat if orig_lat is not None else defaults["orig"][0]
    o_lon = orig_lon if orig_lon is not None else defaults["orig"][1]
    d_lat = dest_lat if dest_lat is not None else defaults["dest"][0]
    d_lon = dest_lon if dest_lon is not None else defaults["dest"][1]

    is_cold = reg_key not in _REGION_CACHE
    ctx = load_region_context(reg_key)
    routes = evaluate_and_route(ctx, o_lat, o_lon, d_lat, d_lon, lambda_risk, severity)
    req_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)

    return JSONResponse({
        "region": reg_key,
        "region_meta": defaults,
        "telemetry_source": ctx["telemetry_source"],
        "latency_ms": {
            "execution_mode": "cold_start" if is_cold else "warm_cache",
            "dynamodb_query_ms": ctx["dynamodb_query_ms"],
            "stgat_mc_inference_ms": ctx["stgat_inference_ms"],
            "end_to_end_api_ms": req_ms,
        },
        "hazard_geojson": ctx["hazard_geojson"],
        "routes": routes,
    })


app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
def serve_dashboard():
    return FileResponse("frontend/index.html")


lambda_handler = Mangum(app) if Mangum is not None else None