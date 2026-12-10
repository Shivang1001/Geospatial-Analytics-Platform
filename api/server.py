import json
import os
import h3
import torch
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from ml_core.graph_builder import (
    DEFAULT_BBOX,
    build_spatial_road_graph,
    enrich_with_dem_slope,
    fetch_hazards_from_dynamodb,
)
from ml_core.st_gat_model import UncertaintySTGAT
from routing.cvar_router import WEIGHTS_PATH, annotate_graph_risk, find_optimal_routes

app = FastAPI(title="Cloud-Native Disaster Spatial Decision Support System")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# In-memory cache so interactive UI slider updates execute in < 40 ms
_STATE: dict = {}


def get_system_state() -> dict:
    if _STATE:
        return _STATE

    torch.manual_seed(42)
    hazards = enrich_with_dem_slope(DEFAULT_BBOX, fetch_hazards_from_dynamodb())
    G, pyg_data = build_spatial_road_graph(DEFAULT_BBOX, hazards)

    model = UncertaintySTGAT()
    if os.path.exists(WEIGHTS_PATH):
        model.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))

    means, stds = model.predict_with_uncertainty(pyg_data, mc_samples=15)

    features = []
    for cell, info in hazards.items():
        # h3 v4 returns ((lat, lon), ...); GeoJSON requires [lon, lat]
        boundary = h3.cell_to_boundary(cell)
        ring = [[float(lon), float(lat)] for lat, lon in boundary]
        ring.append(ring[0])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "h3_index": cell,
                "mean_hazard": info.get("mean_hazard", 0.0),
                "landslide_hazard": info.get("landslide_hazard", 0.0),
                "slope_deg": info.get("slope_deg", 0.0),
                "uncertainty": info.get("uncertainty", 0.0),
            },
        })

    _STATE["G"] = G
    _STATE["means"] = means.numpy()
    _STATE["stds"] = stds.numpy()
    _STATE["geojson"] = {"type": "FeatureCollection", "features": features}
    return _STATE


@app.get("/")
def serve_dashboard():
    return FileResponse(os.path.join("frontend", "index.html"))


@app.get("/api/telemetry")
def get_telemetry(
    lambda_risk: float = Query(2.0, ge=0.0, le=6.0),
    severity: float = Query(1.4, ge=0.5, le=3.0),
    orig_lat: float = Query(30.285),
    orig_lon: float = Query(78.985),
    dest_lat: float = Query(30.460),
    dest_lon: float = Query(79.250),
):
    state = get_system_state()
    G = annotate_graph_risk(
        state["G"],
        state["means"],
        state["stds"],
        lambda_risk=lambda_risk,
        severity_scale=severity,
    )
    routes = find_optimal_routes(G, origin_latlon=(orig_lat, orig_lon), dest_latlon=(dest_lat, dest_lon))
    return {
        "hazard_geojson": state["geojson"],
        "routes": routes,
    }


def lambda_handler(event, context):
    """AWS Lambda entrypoint for serverless deployment."""
    params = event.get("queryStringParameters") or {}
    payload = get_telemetry(
        lambda_risk=float(params.get("lambda_risk", 2.0)),
        severity=float(params.get("severity", 1.4)),
        orig_lat=float(params.get("orig_lat", 30.285)),
        orig_lon=float(params.get("orig_lon", 78.985)),
        dest_lat=float(params.get("dest_lat", 30.460)),
        dest_lon=float(params.get("dest_lon", 79.250)),
    )
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
        "body": json.dumps(payload),
    }