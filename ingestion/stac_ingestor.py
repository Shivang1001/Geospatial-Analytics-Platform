import os
from datetime import datetime, timezone
from decimal import Decimal
import boto3
import h3
import numpy as np
import rasterio
from rasterio.warp import transform as warp_coords
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from pystac_client import Client

STAC_URL = "https://earth-search.aws.element84.com/v1"
# Bounding box: Rudraprayag / Chamoli Himalayan corridor (Uttarakhand)
DEFAULT_BBOX = [78.95, 30.25, 79.35, 30.55]  # [min_lon, min_lat, max_lon, max_lat]
H3_RESOLUTION = 8  # ~0.74 km^2 per hexagon


def get_dynamodb_table():
    endpoint = os.getenv("AWS_ENDPOINT_URL")  # Uses real AWS by default
    dynamodb = boto3.resource("dynamodb", region_name="us-west-2", endpoint_url=endpoint)
    return dynamodb.Table("HazardHexGrid")


def read_cog_window(href: str, bbox_wgs84: list[float]) -> tuple[np.ndarray, rasterio.Affine, str]:
    """Streams only the AOI bounding box from a public Sentinel-2 COG on AWS S3."""
    with rasterio.open(href) as src:
        proj_bounds = transform_bounds("EPSG:4326", src.crs, *bbox_wgs84)
        window = from_bounds(*proj_bounds, transform=src.transform)
        data = src.read(1, window=window).astype(np.float32)
        win_transform = src.window_transform(window)
        return data, win_transform, src.crs.to_string()


def compute_hazard_hexagons(bbox: list[float], date_range: str) -> dict[str, dict]:
    catalog = Client.open(STAC_URL)
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": 25}},
        max_items=1,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(f"No low-cloud Sentinel-2 COG scenes found for {date_range}")

    item = items[0]
    print(f"Streaming Sentinel-2 scene: {item.id}")

    green, transform, crs = read_cog_window(item.assets["green"].href, bbox)
    nir, _, _ = read_cog_window(item.assets["nir"].href, bbox)

    # Normalized Difference Water Index: NDWI = (Green - NIR) / (Green + NIR)
    denom = np.where((green + nir) == 0, 1e-6, green + nir)
    ndwi = (green - nir) / denom

    hex_buckets: dict[str, list[float]] = {}
    rows, cols = ndwi.shape
    step = 4  # Sample every 40m for fast serverless execution

    r_idx, c_idx = np.meshgrid(np.arange(0, rows, step), np.arange(0, cols, step), indexing="ij")
    xs, ys = rasterio.transform.xy(transform, r_idx.ravel(), c_idx.ravel())
    lons, lats = warp_coords(crs, "EPSG:4326", xs, ys)
    vals = ndwi[r_idx, c_idx].ravel()

    for lat, lon, val in zip(lats, lons, vals):
        if np.isnan(val):
            continue
        cell = h3.latlng_to_cell(lat, lon, H3_RESOLUTION)
        flood_prob = float(np.clip((val + 0.1) / 0.5, 0.0, 1.0))
        hex_buckets.setdefault(cell, []).append(flood_prob)

    aggregated = {}
    for cell, probs in hex_buckets.items():
        arr = np.array(probs)
        aggregated[cell] = {
            "mean_hazard": float(np.mean(arr)),
            "max_hazard": float(np.max(arr)),
            "uncertainty": float(np.std(arr)),
            "scene_id": item.id,
        }
    return aggregated


def persist_to_dynamodb(hex_data: dict[str, dict]):
    table = get_dynamodb_table()
    now_iso = datetime.now(timezone.utc).isoformat()
    with table.batch_writer() as batch:
        for cell, metrics in hex_data.items():
            batch.put_item(
                Item={
                    "h3_index": cell,
                    "timestamp": now_iso,
                    "mean_hazard": Decimal(str(round(metrics["mean_hazard"], 4))),
                    "max_hazard": Decimal(str(round(metrics["max_hazard"], 4))),
                    "uncertainty": Decimal(str(round(metrics["uncertainty"], 4))),
                    "scene_id": metrics["scene_id"],
                }
            )
    print(f"Persisted {len(hex_data)} H3 hazard cells to AWS DynamoDB.")


if __name__ == "__main__":
    hazards = compute_hazard_hexagons(DEFAULT_BBOX, "2023-07-01/2023-08-30")
    persist_to_dynamodb(hazards)