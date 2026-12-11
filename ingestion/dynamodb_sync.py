import json
import os
import time
from datetime import datetime, timezone
from decimal import Decimal
import boto3
from boto3.dynamodb.conditions import Key

DATA_PATH = os.path.join("data", "multiregion_hazards.json")
TABLE_NAME = "MultiRegionHazardGrid"


def to_decimal(val: float) -> Decimal:
    return Decimal(str(round(float(val), 4)))


def sync_multiregion_to_dynamodb(
    data_path: str = DATA_PATH,
    table_name: str = TABLE_NAME,
    h3_res: int = 8,
    region_name: str = "us-west-2",
) -> dict:
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    dynamodb = boto3.resource("dynamodb", region_name=region_name)
    table = dynamodb.Table(table_name)
    now_iso = datetime.now(timezone.utc).isoformat()

    counts = {}
    t0 = time.perf_counter()

    with table.batch_writer() as batch:
        for region_key, region_blob in dataset.items():
            h3_map = region_blob["h3_grids"][f"res_{h3_res}"]
            for cell, info in h3_map.items():
                batch.put_item(
                    Item={
                        "region_id": region_key,
                        "h3_index": cell,
                        "h3_res": h3_res,
                        "mean_hazard": to_decimal(info["mean_hazard"]),
                        "max_hazard": to_decimal(info["max_hazard"]),
                        "optical_hazard": to_decimal(info.get("optical_hazard", info["mean_hazard"])),
                        "sar_flood_drop": to_decimal(info.get("sar_flood_drop", 0.0)),
                        "sar_landslide_disturb": to_decimal(info.get("sar_landslide_disturb", 0.0)),
                        "sar_coverage": to_decimal(info.get("sar_coverage", 0.0)),
                        "slope_deg": to_decimal(info.get("slope_deg", 0.0)),
                        "uncertainty": to_decimal(info["uncertainty"]),
                        "updated_at": now_iso,
                    }
                )
            counts[region_key] = len(h3_map)

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {"table": table_name, "synced_counts": counts, "total_items": sum(counts.values()), "sync_time_s": elapsed_s}


def query_region_hazards(region_key: str, table_name: str = TABLE_NAME, region_name: str = "us-west-2") -> dict[str, dict]:
    """Queries all H3 hazard cells for a single region partition without scanning the whole table."""
    dynamodb = boto3.resource("dynamodb", region_name=region_name)
    table = dynamodb.Table(table_name)

    items = []
    resp = table.query(KeyConditionExpression=Key("region_id").eq(region_key))
    items.extend(resp.get("Items", []))
    while "LastEvaluatedKey" in resp:
        resp = table.query(
            KeyConditionExpression=Key("region_id").eq(region_key),
            ExclusiveStartKey=resp["LastEvaluatedKey"],
        )
        items.extend(resp.get("Items", []))

    return {
        it["h3_index"]: {
            "mean_hazard": float(it["mean_hazard"]),
            "max_hazard": float(it["max_hazard"]),
            "sar_flood_drop": float(it["sar_flood_drop"]),
            "sar_landslide_disturb": float(it["sar_landslide_disturb"]),
            "slope_deg": float(it["slope_deg"]),
            "uncertainty": float(it["uncertainty"]),
        }
        for it in items
    }


if __name__ == "__main__":
    summary = sync_multiregion_to_dynamodb()
    print(f"DynamoDB Sync Summary: {json.dumps(summary)}")

    for reg in ("uttarakhand", "wayanad"):
        queried = query_region_hazards(reg)
        sample_cell, sample_val = next(iter(queried.items()))
        print(f"Partition Query [{reg}] -> {len(queried)} items (Sample {sample_cell}: {sample_val})")