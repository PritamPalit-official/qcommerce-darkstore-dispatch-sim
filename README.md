# Bengaluru Quick-Commerce Dark-Store Catchment & Rider Dispatch Simulator

**Live Streamlit App:** [https://pritampalit-official-qcommerce-darkstore-dispatch-si-app-9t22fg.streamlit.app/](https://pritampalit-official-qcommerce-darkstore-dispatch-si-app-9t22fg.streamlit.app/)

Geospatial isochrone modeling and discrete-event Monte Carlo rider dispatch simulator for hyperlocal quick-commerce operations across **16 Bengaluru dark stores** and **180 ward/pincode demand centroids** (`seed=42`).

![Bengaluru Dark-Store Catchment & Cannibalization](images/bengaluru_catchment_map.png)

## Key Capabilities

1. **Traffic-Adjusted Hyperlocal Catchment (`qdispatchkit/geospatial.py`)**
   - Models 16 Bengaluru dark stores (`Koramangala`, `Indiranagar`, `HSR Layout`, `Whitefield`, `Electronic City`, `Jayanagar`, `Bellandur`, `Marathahalli`, `Yelahanka`, `Malleswaram`, `JP Nagar`, `Rajajinagar`, `BTM`, `Hebbal`, `Kalyan Nagar`, `Sarjapur`) and 180 demand centroids within Bengaluru bounds (`12.83–13.08 N, 77.49–77.75 E`).
   - Combines vectorized **Haversine** distances (`1.28x` road circuity factor, `3.5 min` base picker prep) with **`scipy.spatial.cKDTree`** spatial indexing and corridor-calibrated speed matrices (**Peak Hour 19:00–21:00 = `14.5 km/h`** vs **Off-Peak = `24.0 km/h`**).
   - Quantifies **under-served demand pockets (`>15 min` ETA)**, **peak vs off-peak ETA divergence**, traffic-matrix catchment reassignment vs naive straight-line `cKDTree`, and **dark-store cannibalization (`<= 1.8 km` overlap)**.

2. **Discrete-Event Monte Carlo Dispatch & Pareto Sweep (`qdispatchkit/simulator.py`)**
   - Simulates **12,000 peak-hour orders** (12 peak sessions of 1,000 orders; picker prep `2.5–4.5 min`, stochastic peak speed, return trips) comparing:
     - **Immediate Single-Order Dispatch** (`1 order / trip`)
     - **3-Minute Smart Order Batching** (pairing co-directional orders ready within `180 s` and `<= 600 m` dropoff proximity)
   - Sweeps active fleet size from **`120` to `260` riders** to trace the **Pareto Frontier**: `% Orders Delivered <15 Mins (SLA)` vs `Rider Cost per Order (INR)`.

![Pareto Frontier: SLA vs Rider Cost per Order](images/pareto_sla_vs_cost.png)

## Verified Simulation Metrics (`assets/readout_snapshot.json`)

### Geospatial Catchment & Cannibalization
- **Mean Peak ETA (`14.5 km/h`)**: `14.78 min` (P90: `26.69 min`) vs **Off-Peak (`24.0 km/h`)**: `10.42 min` (P90: `17.52 min`) — **`+4.36 min`** average traffic divergence.
- **Under-Served Pockets (`>15 min` Peak ETA)**: `62 / 180` centroids (`34.44%` of centroids, `32.74%` of demand) vs `26 / 180` centroids (`14.44%`) off-peak.
- **Traffic Reassignment vs Naive `cKDTree`**: `4` centroids (`2.22%`) shift store assignment under peak corridor congestion.
- **Cannibalization (`<= 1.8 km` overlap)**: `2` overlapping dark-store pairs (**Koramangala–BTM** at `1.626 km` and **Malleswaram–Rajajinagar** at `1.521 km`), covering `12` centroids (`6.67%` of centroids, `7.80%` of demand).

### Dispatch Policy Comparison (12,000 Peak Orders)

| Fleet Size | Immediate `<15m` SLA | Smart Batch `<15m` SLA | SLA Delta | Immediate Cost/Order | Smart Batch Cost/Order | Cost Savings |
|---:|---:|---:|---:|---:|---:|---:|
| 120 | 20.45% | 21.96% | +1.51 pp | INR 64.85 | INR 58.84 | INR 6.01 (9.27%) |
| 140 | 27.31% | 30.72% | +3.41 pp | INR 67.15 | INR 61.14 | INR 6.01 (8.95%) |
| 160 | 37.37% | 39.88% | +2.51 pp | INR 69.45 | INR 63.44 | INR 6.01 (8.65%) |
| 180 | 43.94% | 46.04% | +2.10 pp | INR 71.75 | INR 65.74 | INR 6.01 (8.38%) |
| 200 | 49.68% | 51.13% | +1.45 pp | INR 74.05 | INR 68.04 | INR 6.01 (8.12%) |
| 220 | 54.50% | 55.11% | +0.61 pp | INR 76.35 | INR 70.34 | INR 6.01 (7.87%) |
| 240 | 58.06% | 58.19% | +0.13 pp | INR 78.65 | INR 72.64 | INR 6.01 (7.64%) |
| 260 | 61.36% | 60.88% | -0.48 pp | INR 80.95 | INR 74.94 | INR 6.01 (7.42%) |

- **Smart Batching Adoption (`<= 600 m`, `180 s`)**: `3,256 / 12,000` orders batched (`27.13%` batch rate), reducing total rider trips from `12,000` to `10,372` (`1,628` trips saved, `-13.57%`) and total distance from `63,372.0 km` to `56,781.5 km`.

![Dispatch Economics Breakdown](images/dispatch_economics_breakdown.png)

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate  # or source .venv/bin/activate
pip install -r requirements.txt

# Run geospatial + Monte Carlo pipeline (generates assets/ and images/)
python -m qdispatchkit.pipeline

# Run test suite (4/4 tests passing)
pytest -v

# Launch interactive Streamlit Dispatch & Pareto UI
streamlit run app.py
```

## Project Structure

```text
qcommerce-darkstore-dispatch-sim/
├── .github/workflows/ci.yml
├── assets/
│   ├── pareto_sweep.csv
│   └── readout_snapshot.json
├── images/
│   ├── bengaluru_catchment_map.png
│   ├── dispatch_economics_breakdown.png
│   └── pareto_sla_vs_cost.png
├── qdispatchkit/
│   ├── __init__.py
│   ├── charts.py
│   ├── geospatial.py
│   ├── pipeline.py
│   └── simulator.py
├── tests/
│   └── test_qcommerce_dispatch.py
├── app.py
├── pytest.ini
├── README.md
└── requirements.txt
```
