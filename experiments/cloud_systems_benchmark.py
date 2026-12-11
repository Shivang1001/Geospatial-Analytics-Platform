import json
import os
import numpy as np
from fastapi.testclient import TestClient
from api.server import _REGION_CACHE, app
from ml_core.multiregion_graph import DATA_PATH

SYS_JSON_PATH = os.path.join("experiments", "systems_results.json")
SYS_TEX_PATH = os.path.join("experiments", "systems_table.tex")


def run_cloud_systems_benchmark():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    io_summary = {}
    for reg in ("uttarakhand", "wayanad"):
        opt_io = dataset[reg]["io_telemetry"]
        sar_io = dataset[reg]["sar_io_telemetry"]
        full_mb = opt_io["full_cog_archive_mb"] + sar_io["full_sar_archive_mb"]
        stream_mb = opt_io["streamed_window_mb"] + sar_io["streamed_sar_window_mb"]
        io_summary[reg] = {
            "full_archive_mb": round(full_mb, 2),
            "streamed_cog_mb": round(stream_mb, 2),
            "bandwidth_savings_pct": round((1.0 - stream_mb / full_mb) * 100.0, 2),
            "h3_res8_cells": len(dataset[reg]["h3_grids"]["res_8"]),
        }

    client = TestClient(app)
    latency_summary = {}

    for reg in ("uttarakhand", "wayanad"):
        _REGION_CACHE.clear()
        # Cold-start call (includes live AWS DynamoDB Query + Graph Load + 20-pass ST-GAT)
        cold_resp = client.get(f"/api/telemetry?region={reg}").json()
        cold_metrics = cold_resp["latency_ms"]

        # 30 warm-container API invocations
        warm_times = []
        for _ in range(30):
            r = client.get(f"/api/telemetry?region={reg}&lambda_risk=2.0").json()
            warm_times.append(r["latency_ms"]["end_to_end_api_ms"])

        warm_arr = np.array(warm_times)
        latency_summary[reg] = {
            "dynamodb_query_ms": cold_metrics["dynamodb_query_ms"],
            "stgat_mc_inference_ms": cold_metrics["stgat_mc_inference_ms"],
            "cold_start_total_ms": cold_metrics["end_to_end_api_ms"],
            "warm_mean_ms": round(float(np.mean(warm_arr)), 2),
            "warm_p95_ms": round(float(np.percentile(warm_arr, 95)), 2),
        }

    results = {"io_efficiency": io_summary, "serverless_latency": latency_summary}
    with open(SYS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Export IEEE/Elsevier LaTeX table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cloud-Native COG Data Reduction and Serverless Inference Latency}",
        r"\label{tab:systems}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Corridor} & \textbf{Full Archive} & \textbf{COG Stream} & \textbf{Savings} & \textbf{DynamoDB} & \textbf{Warm API (p95)} \\",
        r"\midrule",
    ]
    labels = {"uttarakhand": "Uttarakhand (978 edges)", "wayanad": "Wayanad (18,809 edges)"}
    for reg in ("uttarakhand", "wayanad"):
        io_r = io_summary[reg]
        lat_r = latency_summary[reg]
        lines.append(
            f"{labels[reg]} & {io_r['full_archive_mb']:,.1f}\\,MB & {io_r['streamed_cog_mb']:,.1f}\\,MB & "
            f"{io_r['bandwidth_savings_pct']:.2f}\\% & {lat_r['dynamodb_query_ms']:.1f}\\,ms & "
            f"{lat_r['warm_mean_ms']:.1f}\\,ms ({lat_r['warm_p95_ms']:.1f}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(SYS_TEX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("=== REAL CLOUD-NATIVE SYSTEMS BENCHMARK ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run_cloud_systems_benchmark()