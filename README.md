# Cloud-Native Geospatial Disaster Spatial Decision Support System (SDSS)

A zero-storage, serverless geospatial analytics and emergency routing platform combining **AWS Open Data Cloud-Optimized GeoTIFFs (COGs)**, **Uber H3 spatial indexing on Amazon DynamoDB**, **Heteroscedastic Graph Attention Networks (ST-GAT)**, and **Conditional Value-at-Risk ($\text{CVaR}_{0.90}$) stochastic routing**.

---

## System Architecture

```text
[AWS Open Data STAC API] ──(HTTP Range COG Streaming)──> [Sentinel-2 NDWI + Copernicus 30m DEM]
                                                                       │
                                                          (H3 Hexagonal Aggregation, res=8)
                                                                       ▼
[MapLibre GL JS Dashboard] <──(FastAPI / AWS Lambda)── [Amazon DynamoDB: HazardHexGrid]
          ▲                                                            │
          │                                              (OSMnx Road Graph + PyG Tensors)
          └──────────(CVaR-90 Risk-Averse Routes)────── [MC-Dropout ST-GAT (GATv2Conv)]