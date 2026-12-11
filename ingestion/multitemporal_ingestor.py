import json
import os
import time
import urllib.request
import h3
import numpy as np
import rasterio
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds
from pystac_client import Client

STAC_URL = "https://earth-search.aws.element84.com/v1"
OUTPUT_PATH = os.path.join("data", "multiregion_hazards.json")

STUDY_REGIONS = {
    "uttarakhand": {
        "name": "Rudraprayag-Chamoli Corridor (Western Himalayas)",
        "bbox": [78.95, 30.25, 79.35, 30.55],  # [min_lon, min_lat, max_lon, max_lat]
        "pre_window": "2023-04-15/2023-06-05",
        "post_window": "2023-07-15/2023-09-20",
        "grid_shape": (1000, 1300),
    },
    "wayanad": {
        "name": "Chooralmala-Nilambur Corridor (Western Ghats)",
        "bbox": [76.00, 11.40, 76.30, 11.68],
        "pre_window": "2024-03-01/2024-05-15",
        "post_window": "2024-08-01/2024-10-20",
        "grid_shape": (950, 1050),
    },
}


def get_remote_file_bytes(url: str) -> int:
    """Queries exact S3 COG object size in bytes via HTTP HEAD."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as resp:
            return int(resp.headers.get("Content-Length", 0))
    except Exception:
        return 0


def read_reprojected_band(href: str, bbox: list[float], dst_shape: tuple[int, int], dst_transform, is_mask: bool = False):
    """Streams only the AOI window from a remote COG and reprojects onto the common grid."""
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    resampling = Resampling.nearest if is_mask else Resampling.bilinear

    with rasterio.open(href) as src:
        proj_bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        win = window_from_bounds(*proj_bounds, transform=src.transform)
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if win.width <= 1 or win.height <= 1:
            return dst, 0

        raw = src.read(1, window=win).astype(np.float32)
        bytes_read = int(raw.nbytes)
        src_win_transform = src.window_transform(win)

        reproject(
            source=raw,
            destination=dst,
            src_transform=src_win_transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            resampling=resampling,
            src_nodata=src.nodata if src.nodata is not None else 0,
            dst_nodata=np.nan,
        )
    return dst, bytes_read


def build_cloud_free_composite(catalog: Client, bbox: list[float], date_range: str, shape: tuple[int, int], dst_transform):
    """Builds a cloud-masked median composite across Sentinel-2 L2A COGs for a time window."""
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": 35}},
        max_items=4,
    )
    items = list(search.items())
    bands = ["green", "red", "nir", "swir16"]
    stack = {b: [] for b in bands}
    clear_counts = np.zeros(shape, dtype=np.float32)
    total_scenes = 0
    full_scene_bytes = 0
    streamed_bytes = 0

    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for item in items:
            if not all(b in item.assets for b in bands + ["scl"]):
                continue
            total_scenes += 1

            scl_href = item.assets["scl"].href
            full_scene_bytes += get_remote_file_bytes(scl_href)
            scl, b_read = read_reprojected_band(scl_href, bbox, shape, dst_transform, is_mask=True)
            streamed_bytes += b_read

            # SCL valid clear land/water classes: 4 (veg), 5 (bare soil), 6 (water), 7 (unclassified), 11 (snow/ice)
            valid_mask = np.isin(scl, [4, 5, 6, 7, 11])
            clear_counts += valid_mask.astype(np.float32)

            for b in bands:
                href = item.assets[b].href
                full_scene_bytes += get_remote_file_bytes(href)
                arr, b_read = read_reprojected_band(href, bbox, shape, dst_transform, is_mask=False)
                streamed_bytes += b_read
                arr[~valid_mask] = np.nan
                stack[b].append(arr)

    composite = {}
    for b in bands:
        if stack[b]:
            composite[b] = np.nanmedian(np.stack(stack[b], axis=0), axis=0)
        else:
            composite[b] = np.full(shape, np.nan, dtype=np.float32)

    clear_ratio = clear_counts / max(total_scenes, 1)
    return composite, clear_ratio, {"full_bytes": full_scene_bytes, "streamed_bytes": streamed_bytes}


def extract_dem_slope(catalog: Client, bbox: list[float], shape: tuple[int, int], dst_transform):
    """Streams Copernicus 30m DEM COGs and computes terrain slope in degrees."""
    search = catalog.search(collections=["cop-dem-glo-30"], bbox=bbox, max_items=4)
    items = list(search.items())
    elev_stack = []
    full_bytes, streamed_bytes = 0, 0

    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for item in items:
            asset = item.assets.get("data") or next((a for a in item.assets.values() if a.href.endswith(".tif")), None)
            if asset is None:
                continue
            full_bytes += get_remote_file_bytes(asset.href)
            arr, b_read = read_reprojected_band(asset.href, bbox, shape, dst_transform, is_mask=False)
            streamed_bytes += b_read
            elev_stack.append(arr)

    elev = np.nanmean(np.stack(elev_stack, axis=0), axis=0) if elev_stack else np.zeros(shape, dtype=np.float32)
    mean_lat = 0.5 * (bbox[1] + bbox[3])
    dy_m = abs(dst_transform.e) * 111320.0
    dx_m = abs(dst_transform.a) * 111320.0 * np.cos(np.radians(mean_lat))
    dy, dx = np.gradient(np.nan_to_num(elev, nan=0.0), dy_m, dx_m)
    slope_deg = np.degrees(np.arctan(np.hypot(dx, dy)))
    return slope_deg, {"full_bytes": full_bytes, "streamed_bytes": streamed_bytes}


def process_region(region_key: str, cfg: dict, resolutions: tuple[int, ...] = (7, 8, 9)) -> dict:
    t0 = time.perf_counter()
    catalog = Client.open(STAC_URL)
    bbox = cfg["bbox"]
    shape = cfg["grid_shape"]
    dst_transform = transform_from_bounds(*bbox, shape[1], shape[0])

    print(f"\n[{region_key.upper()}] Streaming pre-monsoon Sentinel-2 COGs ({cfg['pre_window']})...")
    pre_comp, pre_clear, pre_io = build_cloud_free_composite(catalog, bbox, cfg["pre_window"], shape, dst_transform)

    print(f"[{region_key.upper()}] Streaming post-disaster Sentinel-2 COGs ({cfg['post_window']})...")
    post_comp, post_clear, post_io = build_cloud_free_composite(catalog, bbox, cfg["post_window"], shape, dst_transform)

    print(f"[{region_key.upper()}] Streaming Copernicus 30m DEM COGs...")
    slope_deg, dem_io = extract_dem_slope(catalog, bbox, shape, dst_transform)

    eps = 1e-5
    pre_mndwi = (pre_comp["green"] - pre_comp["swir16"]) / (pre_comp["green"] + pre_comp["swir16"] + eps)
    post_mndwi = (post_comp["green"] - post_comp["swir16"]) / (post_comp["green"] + post_comp["swir16"] + eps)
    pre_ndvi = (pre_comp["nir"] - pre_comp["red"]) / (pre_comp["nir"] + pre_comp["red"] + eps)
    post_ndvi = (post_comp["nir"] - post_comp["red"]) / (post_comp["nir"] + post_comp["red"] + eps)

    # Physical change signatures: flood expansion (delta MNDWI) + steep-slope vegetation stripping (delta NDVI)
    flood_surge = np.clip(post_mndwi - pre_mndwi, 0.0, 1.0)
    slope_factor = np.clip((slope_deg - 15.0) / 35.0, 0.0, 1.0)
    landslide_scar = np.clip(pre_ndvi - post_ndvi, 0.0, 1.0) * slope_factor

    # Composite physical impact & cloud-occlusion observation uncertainty
    composite_impact = np.clip(0.55 * flood_surge + 0.45 * landslide_scar + 0.25 * slope_factor, 0.0, 1.0)
    obs_uncertainty = np.clip(1.0 - np.minimum(pre_clear, post_clear), 0.02, 1.0)

    # Aggregate into multi-resolution H3 grids (r=7, 8, 9) for sensitivity analysis
    rows, cols = np.meshgrid(np.arange(0, shape[0], 2), np.arange(0, shape[1], 2), indexing="ij")
    lons, lats = rasterio.transform.xy(dst_transform, rows.ravel(), cols.ravel())
    imp_vals = composite_impact[rows, cols].ravel()
    fld_vals = flood_surge[rows, cols].ravel()
    lnd_vals = landslide_scar[rows, cols].ravel()
    slp_vals = slope_deg[rows, cols].ravel()
    unc_vals = obs_uncertainty[rows, cols].ravel()

    h3_grids = {}
    for res in resolutions:
        buckets: dict[str, list[tuple[float, float, float, float, float]]] = {}
        for lat, lon, imp, fld, lnd, slp, unc in zip(lats, lons, imp_vals, fld_vals, lnd_vals, slp_vals, unc_vals):
            cell = h3.latlng_to_cell(float(lat), float(lon), res)
            buckets.setdefault(cell, []).append((float(imp), float(fld), float(lnd), float(slp), float(unc)))

        res_dict = {}
        for cell, records in buckets.items():
            arr = np.array(records, dtype=np.float32)
            valid_imp = arr[:, 0][~np.isnan(arr[:, 0])]
            mean_h = float(np.mean(valid_imp)) if len(valid_imp) > 0 else 0.05
            max_h = float(np.max(valid_imp)) if len(valid_imp) > 0 else 0.05
            spatial_std = float(np.std(valid_imp)) if len(valid_imp) > 0 else 0.15
            cloud_unc = float(np.mean(arr[:, 4]))
            total_unc = float(np.hypot(spatial_std, 0.35 * cloud_unc))

            res_dict[cell] = {
                "mean_hazard": round(mean_h, 4),
                "max_hazard": round(max_h, 4),
                "flood_surge": round(float(np.nanmean(arr[:, 1])) if len(valid_imp) > 0 else 0.0, 4),
                "landslide_scar": round(float(np.nanmean(arr[:, 2])) if len(valid_imp) > 0 else 0.0, 4),
                "slope_deg": round(float(np.nanmean(arr[:, 3])), 2),
                "uncertainty": round(total_unc, 4),
            }
        h3_grids[f"res_{res}"] = res_dict

    total_full_mb = (pre_io["full_bytes"] + post_io["full_bytes"] + dem_io["full_bytes"]) / (1024 ** 2)
    total_stream_mb = (pre_io["streamed_bytes"] + post_io["streamed_bytes"] + dem_io["streamed_bytes"]) / (1024 ** 2)
    elapsed_s = time.perf_counter() - t0

    return {
        "metadata": cfg,
        "io_telemetry": {
            "full_cog_archive_mb": round(total_full_mb, 2),
            "streamed_window_mb": round(total_stream_mb, 2),
            "bandwidth_savings_pct": round((1.0 - total_stream_mb / max(total_full_mb, 1e-3)) * 100.0, 2),
            "ingestion_wall_time_s": round(elapsed_s, 2),
        },
        "h3_grids": h3_grids,
    }


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    dataset = {}
    for key, cfg in STUDY_REGIONS.items():
        dataset[key] = process_region(key, cfg)
        print(f"[{key.upper()}] IO Telemetry: {json.dumps(dataset[key]['io_telemetry'])}")
        print(f"[{key.upper()}] H3 Cell Counts -> res7: {len(dataset[key]['h3_grids']['res_7'])}, res8: {len(dataset[key]['h3_grids']['res_8'])}, res9: {len(dataset[key]['h3_grids']['res_9'])}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f)
    print(f"\nSaved dual-region multi-temporal dataset to {OUTPUT_PATH}")