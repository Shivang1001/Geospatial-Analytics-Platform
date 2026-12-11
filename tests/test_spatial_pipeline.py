import json
import os
import h3
import torch
from ingestion.dynamodb_sync import query_region_hazards
from ml_core.multiregion_graph import DATA_PATH, build_region_pyg_dataset


def test_multiregion_json_integrity():
    assert os.path.exists(DATA_PATH), "Missing multiregion_hazards.json"
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    for region in ("uttarakhand", "wayanad"):
        assert region in dataset
        for res_key in ("res_7", "res_8", "res_9"):
            grid = dataset[region]["h3_grids"][res_key]
            assert len(grid) > 100
            for cell, info in list(grid.items())[:25]:
                assert h3.is_valid_cell(cell)
                assert 0.0 <= info["mean_hazard"] <= 1.0
                assert 0.0 <= info["uncertainty"] <= 1.0
                assert "sar_coverage" in info


def test_pyg_graph_tensors_and_targets():
    for region in ("uttarakhand", "wayanad"):
        G, pyg_data, stats = build_region_pyg_dataset(region_key=region, h3_res=8)
        assert pyg_data.x.shape == (G.number_of_nodes(), 4)
        assert pyg_data.edge_attr.shape == (G.number_of_edges(), 11)
        assert pyg_data.y_mean.shape == (G.number_of_edges(),)
        assert pyg_data.y_log_var.shape == (G.number_of_edges(),)

        assert not torch.isnan(pyg_data.x).any()
        assert not torch.isnan(pyg_data.edge_attr).any()
        assert not torch.isnan(pyg_data.y_mean).any()
        assert (pyg_data.y_mean >= 1.0).all()
        assert stats["severely_disrupted_edges"] > 0


def test_dynamodb_partition_queries():
    uk_items = query_region_hazards("uttarakhand")
    wy_items = query_region_hazards("wayanad")
    assert len(uk_items) == 1725
    assert len(wy_items) == 1453