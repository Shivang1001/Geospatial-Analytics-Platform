import json
import os
import time
import urllib.request
import warnings
import h3
import numpy as np
import planetary_computer
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds
from pystac_client import Client

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
DATA_PATH = os.path.join("data", "multiregion_hazards.json")


def get_remote_file_bytes(url: str) -> int:
    """Queries remote COG object size in bytes via HTTP HEAD."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as resp:
            return int(resp.headers.get("Content-Length", 0))
    except Exception:
        return 0


def read_sar_window(href: str, bbox: list[float], dst_shape: tuple[int, int], dst_transform, max_retries: int = 3):
    """Streams an AOI window from a Sentinel-1 RTC COG with automatic retry on truncated reads."""
    dst = np.full(dst_shape, np.nan, dtype=np.float32)

    for attempt in range(1, max_retries + 1):
        try:
            with rasterio.open(href) as src:
                proj_bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
                win = window_from_bounds(*proj_bounds, transform=src.transform)
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                if win.width <= 1 or win.height <= 1:
                    return dst, 0

                raw = src.read(1, window=win).astype(np.float32)
                bytes_read = int(raw.nbytes)
                nodata_val = src.nodata if src.nodata is not None else -32768.0
                raw[np.isclose(raw, nodata_val) | (raw <= 0.0)] = np.nan

                reproject(
                    source=raw,
                    destination=dst,
                    src_transform=src.window_transform(win),
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs="EPSG:4326",
                    resampling=Resampling.bilinear,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                )
            dst[dst <= 0.0] = np.nan
            return dst, bytes_read
        except RasterioIOError as exc:
            if attempt < max_retries:
                time.sleep(2 * attempt)
            else:
                print(f"  [WARN] Skipping truncated SAR tile after {max_retries} attempts: {exc}")
                return np.full(dst_shape, np.nan, dtype=np.float32), 0


def build_sar_composite_db(catalog: Client, bbox: list[float], date_range: str, shape: tuple[int, int], dst_transform):
    """Mosaics Sentinel-1 RTC passes in linear power and converts to decibels (dB)."""
    search = catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=bbox,
        datetime=date_range,
        max_items=4,
    )
    items = list(search.items())[:4]
    pols = ["vv", "vh"]
    linear_stack = {p: [] for p in pols}
    full_bytes, streamed_bytes = 0, 0

    gdal_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MAX_RETRY": "5",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_TIMEOUT": "30",
        "GDAL_HTTP_CONNECTTIMEOUT": "15",
    }

    with rasterio.Env(**gdal_opts):
        for item in items:
            if not all(p in item.assets for p in pols):
                continue
            for p in pols:
                href = item.assets[p].href
                full_bytes += get_remote_file_bytes(href)
                arr, b_read = read_sar_window(href, bbox, shape, dst_transform)
                streamed_bytes += b_read
                if np.any(~np.isnan(arr)):
                    linear_stack[p].append(arr)

    db_composite = {}
    coverage_mask = np.zeros(shape, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for p in pols:
            if linear_stack[p]:
                lin_mean = np.nanmean(np.stack(linear_stack[p], axis=0), axis=0)
                valid = ~np.isnan(lin_mean) & (lin_mean > 0.0)
                coverage_mask |= valid
                db_arr = np.full(shape, np.nan, dtype=np.float32)
                db_arr[valid] = 10.0 * np.log10(np.maximum(lin_mean[valid], 1e-6))
                db_composite[p] = db_arr
            else:
                db_composite[p] = np.full(shape, np.nan, dtype=np.float32)

    return db_composite, coverage_mask, {"full_bytes": full_bytes, "streamed_bytes": streamed_bytes}


def fuse_sar_into_dataset(data_path: str = DATA_PATH):
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    catalog = Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)

    for region_key, region_data in dataset.items():
        t0 = time.perf_counter()
        cfg = region_data["metadata"]
        bbox = cfg["bbox"]
        shape = tuple(cfg["grid_shape"])
        dst_transform = transform_from_bounds(*bbox, shape[1], shape[0])

        print(f"\n[{region_key.upper()}] Streaming pre-monsoon Sentinel-1 RTC SAR ({cfg['pre_window']})...")
        pre_db, pre_cov, pre_io = build_sar_composite_db(catalog, bbox, cfg["pre_window"], shape, dst_transform)

        print(f"[{region_key.upper()}] Streaming post-disaster Sentinel-1 RTC SAR ({cfg['post_window']})...")
        post_db, post_cov, post_io = build_sar_composite_db(catalog, bbox, cfg["post_window"], shape, dst_transform)

        vv_drop = np.clip((pre_db["vv"] - post_db["vv"]) / 6.0, 0.0, 1.0)
        vh_shift = np.clip(np.abs(post_db["vh"] - pre_db["vh"]) / 5.0, 0.0, 1.0)
        sar_valid = pre_cov & post_cov

        rows, cols = np.meshgrid(np.arange(0, shape[0], 2), np.arange(0, shape[1], 2), indexing="ij")
        lons, lats = rasterio.transform.xy(dst_transform, rows.ravel(), cols.ravel())
        vv_vals = vv_drop[rows, cols].ravel()
        vh_vals = vh_shift[rows, cols].ravel()
        cov_vals = sar_valid[rows, cols].ravel()

        for res_key, h3_map in region_data["h3_grids"].items():
            res = int(res_key.split("_")[1])
            sar_buckets: dict[str, list[tuple[float, float, float]]] = {}
            for lat, lon, vv_v, vh_v, is_cov in zip(lats, lons, vv_vals, vh_vals, cov_vals):
                cell = h3.latlng_to_cell(float(lat), float(lon), res)
                if cell in h3_map:
                    sar_buckets.setdefault(cell, []).append((float(vv_v), float(vh_v), float(is_cov)))

            for cell, info in h3_map.items():
                recs = sar_buckets.get(cell)
                slope_factor = float(np.clip((info["slope_deg"] - 15.0) / 35.0, 0.0, 1.0))
                if recs:
                    arr = np.array(recs, dtype=np.float32)
                    sar_cov_frac = float(np.mean(arr[:, 2]))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        sar_flood = float(np.nanmean(arr[:, 0])) if np.any(~np.isnan(arr[:, 0])) else 0.0
                        sar_vh = float(np.nanmean(arr[:, 1])) if np.any(~np.isnan(arr[:, 1])) else 0.0
                    sar_landslide = float(np.clip(sar_vh * (0.4 + 0.6 * slope_factor), 0.0, 1.0))
                else:
                    sar_cov_frac, sar_flood, sar_landslide = 0.0, 0.0, 0.0

                opt_haz = info["mean_hazard"]
                sar_haz = float(np.clip(0.50 * sar_flood + 0.50 * sar_landslide + 0.20 * slope_factor, 0.0, 1.0))

                if sar_cov_frac > 0.25:
                    w_sar = float(np.clip(0.45 + 0.40 * info["uncertainty"], 0.45, 0.85))
                    fused_haz = (1.0 - w_sar) * opt_haz + w_sar * sar_haz
                    fused_unc = float(np.clip(info["uncertainty"] * (1.0 - 0.35 * sar_cov_frac), 0.03, 0.95))
                else:
                    fused_haz = opt_haz
                    fused_unc = info["uncertainty"]

                info["sar_flood_drop"] = round(sar_flood, 4)
                info["sar_landslide_disturb"] = round(sar_landslide, 4)
                info["sar_coverage"] = round(sar_cov_frac, 3)
                info["optical_hazard"] = opt_haz
                info["mean_hazard"] = round(float(np.clip(fused_haz, 0.0, 1.0)), 4)
                info["max_hazard"] = round(max(info["max_hazard"], sar_haz), 4)
                info["uncertainty"] = round(fused_unc, 4)

        sar_full_mb = (pre_io["full_bytes"] + post_io["full_bytes"]) / (1024 ** 2)
        sar_stream_mb = (pre_io["streamed_bytes"] + post_io["streamed_bytes"]) / (1024 ** 2)
        region_data["sar_io_telemetry"] = {
            "full_sar_archive_mb": round(sar_full_mb, 2),
            "streamed_sar_window_mb": round(sar_stream_mb, 2),
            "sar_bandwidth_savings_pct": round((1.0 - sar_stream_mb / max(sar_full_mb, 1e-3)) * 100.0, 2),
            "sar_fusion_time_s": round(time.perf_counter() - t0, 2),
        }
        print(f"[{region_key.upper()}] SAR IO Telemetry: {json.dumps(region_data['sar_io_telemetry'])}")

    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f)
    print(f"\nUpdated {data_path} with all-weather Sentinel-1 RTC SAR fusion.")


if __name__ == "__main__":
    fuse_sar_into_dataset()