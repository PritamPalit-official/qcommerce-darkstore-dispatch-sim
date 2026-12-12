"""Streamlit interactive dashboard for Bengaluru dark-store catchment and Pareto dispatch."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from qdispatchkit.charts import (
    plot_catchment_and_cannibalization,
    plot_dispatch_economics_breakdown,
    plot_pareto_frontier,
)
from qdispatchkit.geospatial import analyze_catchment
from qdispatchkit.simulator import (
    DEFAULT_FLEET_SIZES,
    NUM_PEAK_ORDERS,
    generate_peak_orders,
    run_fleet_pareto_sweep,
    simulate_dispatch_policy,
)

ROOT = Path(__file__).resolve().parent
SNAPSHOT_PATH = ROOT / "assets" / "readout_snapshot.json"

st.set_page_config(
    page_title="Bengaluru Q-Commerce Dark-Store & Rider Dispatch Simulator",
    page_icon="🛵",
    layout="wide",
)


@st.cache_data(show_spinner="Running Bengaluru geospatial & Monte Carlo simulation...")
def run_interactive_simulation(
    n_orders: int, batch_window_sec: int, batch_proximity_m: int
) -> tuple[dict, pd.DataFrame, object, pd.DataFrame]:
    """Run cached catchment + Pareto sweep for interactive UI exploration."""
    catchment = analyze_catchment(n_centroids=180, seed=42)
    orders_df = generate_peak_orders(catchment, n_orders=n_orders, seed=42)

    rows = []
    for fleet in DEFAULT_FLEET_SIZES:
        for policy in ("immediate", "smart_batch"):
            res = simulate_dispatch_policy(
                orders_df=orders_df,
                fleet_size=fleet,
                policy=policy,
                n_stores=len(catchment.stores_df),
                batch_window_sec=float(batch_window_sec),
                batch_proximity_km=float(batch_proximity_m) / 1000.0,
            )
            rows.append(res.__dict__)
    sweep_df = pd.DataFrame(rows)
    return catchment.metrics, sweep_df, catchment, orders_df


st.title("Bengaluru Hyperlocal Dark-Store Catchment & Rider Dispatch Simulator")
st.caption(
    "16 Bengaluru Dark Stores | 180 Ward/Pincode Demand Centroids | "
    "Peak (14.5 km/h) vs Off-Peak (24.0 km/h) Traffic Matrix | 12,000-Order Pareto Sweep"
)

with st.sidebar:
    st.header("Simulation Controls")
    n_orders = st.select_slider(
        "Peak-Hour Orders (19:00-21:00)",
        options=[6000, 9000, 12000],
        value=NUM_PEAK_ORDERS,
    )
    batch_window_sec = st.slider("Smart Batch Window (sec)", 60, 240, 180, step=30)
    batch_proximity_m = st.slider("Max Dropoff Proximity (m)", 300, 1000, 600, step=100)
    selected_fleet = st.select_slider(
        "Inspect Active Rider Fleet",
        options=DEFAULT_FLEET_SIZES,
        value=180,
    )

    if SNAPSHOT_PATH.exists():
        st.divider()
        snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        st.markdown("**Verified Baseline Snapshot (12,000 orders)**")
        f180 = snap["headline_savings"]["fleet_180_summary"]
        st.write(
            f"- 180R Cost Savings: ₹{f180['cost_savings_per_order_inr']:.2f}/order "
            f"({f180['cost_savings_pct']:.1f}%)"
        )
        st.write(
            f"- 180R SLA Delta: {f180['sla_delta_pp']:+.2f} pp "
            f"({f180['smart_batch_sla_15min_pct']:.1f}% vs {f180['immediate_sla_15min_pct']:.1f}%)"
        )

geo_metrics, sweep_df, catchment, _ = run_interactive_simulation(
    n_orders=n_orders,
    batch_window_sec=batch_window_sec,
    batch_proximity_m=batch_proximity_m,
)

imm_row = sweep_df[
    (sweep_df["policy"] == "immediate") & (sweep_df["fleet_size"] == selected_fleet)
].iloc[0]
bat_row = sweep_df[
    (sweep_df["policy"] == "smart_batch") & (sweep_df["fleet_size"] == selected_fleet)
].iloc[0]
cost_save_inr = float(imm_row["rider_cost_per_order_inr"] - bat_row["rider_cost_per_order_inr"])
sla_delta = float(bat_row["sla_15min_pct"] - imm_row["sla_15min_pct"])

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Under-Served Pockets (>15m Peak)",
    f"{geo_metrics['underserved_centroids_peak']} / 180",
    f"{geo_metrics['underserved_demand_peak_pct']:.1f}% demand",
)
c2.metric(
    "Cannibalized Overlap (<=1.8 km)",
    f"{geo_metrics['cannibalized_store_pairs_count']} pairs",
    f"{geo_metrics['cannibalized_demand_pct']:.1f}% demand overlap",
)
c3.metric(
    f"Smart Batch SLA ({selected_fleet}R)",
    f"{bat_row['sla_15min_pct']:.2f}%",
    f"{sla_delta:+.2f} pp vs Immediate",
)
c4.metric(
    f"Smart Batch Cost/Order ({selected_fleet}R)",
    f"₹{bat_row['rider_cost_per_order_inr']:.2f}",
    f"-₹{cost_save_inr:.2f} / order saved",
)
c5.metric(
    "Batch Share & Trips Saved",
    f"{bat_row['batch_rate_pct']:.1f}% batched",
    f"{int(imm_row['total_trips'] - bat_row['total_trips']):,} fewer trips",
)

tab1, tab2, tab3 = st.tabs(
    [
        "1. Bengaluru Catchment & Cannibalization",
        "2. Pareto Frontier (SLA vs Cost)",
        "3. Latency & Store Economics",
    ]
)

with tab1:
    tmp_map = ROOT / "images" / "_ui_catchment_preview.png"
    plot_catchment_and_cannibalization(catchment, tmp_map)
    st.image(str(tmp_map), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Cannibalized Dark-Store Pairs (<= 1.8 km)")
        st.dataframe(pd.DataFrame(catchment.cannibalized_pairs), use_container_width=True)
    with col_b:
        st.subheader("Dark-Store Catchment Load Breakdown")
        store_tbl = (
            catchment.centroids_df.groupby("peak_store_name", as_index=False)
            .agg(
                centroids=("centroid_id", "count"),
                demand_share_pct=("demand_weight", lambda x: round(float(x.sum() * 100.0), 2)),
                mean_peak_eta_min=("peak_eta_min", lambda x: round(float(x.mean()), 2)),
                underserved=("is_underserved_peak", "sum"),
            )
            .sort_values("demand_share_pct", ascending=False)
        )
        st.dataframe(store_tbl, use_container_width=True)

with tab2:
    tmp_pareto = ROOT / "images" / "_ui_pareto_preview.png"
    plot_pareto_frontier(sweep_df, tmp_pareto)
    st.image(str(tmp_pareto), use_container_width=True)

    st.subheader("Fleet Sweep Policy Comparison (120 - 260 Active Riders)")
    st.dataframe(sweep_df, use_container_width=True)

with tab3:
    tmp_econ = ROOT / "images" / "_ui_econ_preview.png"
    plot_dispatch_economics_breakdown(sweep_df, tmp_econ)
    st.image(str(tmp_econ), use_container_width=True)
