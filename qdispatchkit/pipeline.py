"""End-to-end simulation pipeline generating snapshot JSON and publication charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from qdispatchkit.charts import (
    plot_catchment_and_cannibalization,
    plot_dispatch_economics_breakdown,
    plot_pareto_frontier,
)
from qdispatchkit.geospatial import analyze_catchment
from qdispatchkit.simulator import (
    BATCH_PROXIMITY_KM,
    BATCH_WINDOW_SEC,
    DEFAULT_FLEET_SIZES,
    NUM_PEAK_ORDERS,
    generate_peak_orders,
    run_fleet_pareto_sweep,
)


def run_pipeline(project_root: Path | None = None) -> Dict[str, object]:
    """Execute geospatial catchment analysis, 12,000-order Pareto sweep, charts, and snapshot."""
    root = project_root or Path(__file__).resolve().parent.parent
    images_dir = root / "images"
    assets_dir = root / "assets"
    images_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    catchment = analyze_catchment(n_centroids=180, seed=42)
    orders_df = generate_peak_orders(catchment, n_orders=NUM_PEAK_ORDERS, seed=42)
    sweep_df = run_fleet_pareto_sweep(
        orders_df=orders_df,
        fleet_sizes=DEFAULT_FLEET_SIZES,
        n_stores=len(catchment.stores_df),
    )

    plot_catchment_and_cannibalization(
        catchment, images_dir / "bengaluru_catchment_map.png"
    )
    plot_pareto_frontier(sweep_df, images_dir / "pareto_sla_vs_cost.png")
    plot_dispatch_economics_breakdown(
        sweep_df, images_dir / "dispatch_economics_breakdown.png"
    )

    # Compute headline policy comparison across fleet sizes
    imm = sweep_df[sweep_df["policy"] == "immediate"].set_index("fleet_size")
    bat = sweep_df[sweep_df["policy"] == "smart_batch"].set_index("fleet_size")

    cost_savings_inr = (
        imm["rider_cost_per_order_inr"] - bat["rider_cost_per_order_inr"]
    )
    cost_savings_pct = (
        cost_savings_inr / imm["rider_cost_per_order_inr"] * 100.0
    )
    sla_delta_pp = bat["sla_15min_pct"] - imm["sla_15min_pct"]

    fleet_comparisons = []
    for f in DEFAULT_FLEET_SIZES:
        fleet_comparisons.append(
            {
                "fleet_size": int(f),
                "immediate_sla_15min_pct": float(imm.loc[f, "sla_15min_pct"]),
                "smart_batch_sla_15min_pct": float(bat.loc[f, "sla_15min_pct"]),
                "sla_delta_pp": round(float(sla_delta_pp.loc[f]), 2),
                "immediate_cost_per_order_inr": float(
                    imm.loc[f, "rider_cost_per_order_inr"]
                ),
                "smart_batch_cost_per_order_inr": float(
                    bat.loc[f, "rider_cost_per_order_inr"]
                ),
                "cost_savings_per_order_inr": round(float(cost_savings_inr.loc[f]), 2),
                "cost_savings_pct": round(float(cost_savings_pct.loc[f]), 2),
                "immediate_trips": int(imm.loc[f, "total_trips"]),
                "smart_batch_trips": int(bat.loc[f, "total_trips"]),
                "batch_rate_pct": float(bat.loc[f, "batch_rate_pct"]),
            }
        )

    store_summary = (
        catchment.centroids_df.groupby("peak_store_name", as_index=False)
        .agg(
            assigned_centroids=("centroid_id", "count"),
            demand_share_pct=("demand_weight", lambda x: round(float(x.sum() * 100.0), 2)),
            mean_peak_eta_min=("peak_eta_min", lambda x: round(float(x.mean()), 2)),
            underserved_centroids=("is_underserved_peak", "sum"),
        )
        .sort_values("demand_share_pct", ascending=False)
        .to_dict(orient="records")
    )

    snapshot: Dict[str, object] = {
        "project": "qcommerce-darkstore-dispatch-sim",
        "city": "Bengaluru",
        "simulation_config": {
            "n_dark_stores": len(catchment.stores_df),
            "n_demand_centroids": len(catchment.centroids_df),
            "n_peak_orders": NUM_PEAK_ORDERS,
            "batch_window_sec": int(BATCH_WINDOW_SEC),
            "batch_proximity_m": int(BATCH_PROXIMITY_KM * 1000),
            "fleet_sizes": list(DEFAULT_FLEET_SIZES),
            "seed": 42,
        },
        "geospatial_catchment": catchment.metrics,
        "store_catchment_breakdown": store_summary,
        "pareto_sweep": sweep_df.to_dict(orient="records"),
        "policy_comparison_by_fleet": fleet_comparisons,
        "headline_savings": {
            "min_cost_savings_inr": round(float(cost_savings_inr.min()), 2),
            "max_cost_savings_inr": round(float(cost_savings_inr.max()), 2),
            "mean_cost_savings_inr": round(float(cost_savings_inr.mean()), 2),
            "mean_cost_savings_pct": round(float(cost_savings_pct.mean()), 2),
            "fleet_180_summary": next(
                x for x in fleet_comparisons if x["fleet_size"] == 180
            ),
            "fleet_260_summary": next(
                x for x in fleet_comparisons if x["fleet_size"] == 260
            ),
        },
    }

    snapshot_path = assets_dir / "readout_snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    sweep_df.to_csv(assets_dir / "pareto_sweep.csv", index=False)
    return snapshot


if __name__ == "__main__":
    out = run_pipeline()
    print(
        json.dumps(
            {
                "geospatial_catchment": out["geospatial_catchment"],
                "headline_savings": out["headline_savings"],
            },
            indent=2,
        )
    )
