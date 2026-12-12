"""Unit and integration tests for Bengaluru dark-store catchment and rider dispatch."""

from __future__ import annotations

import numpy as np

from qdispatchkit.geospatial import (
    CANNIBALIZATION_RADIUS_KM,
    LAT_BOUNDS,
    LON_BOUNDS,
    OFFPEAK_SPEED_KMH,
    PEAK_SPEED_KMH,
    analyze_catchment,
    build_store_kdtree,
    generate_demand_centroids,
    get_bengaluru_dark_stores,
    haversine_km,
)
from qdispatchkit.simulator import (
    DEFAULT_FLEET_SIZES,
    generate_peak_orders,
    run_fleet_pareto_sweep,
    simulate_dispatch_policy,
)


def test_haversine_distance_bounds_and_city_geography() -> None:
    """Verify Haversine properties, Bengaluru bounding box, and known store pair distance."""
    stores = get_bengaluru_dark_stores()
    centroids = generate_demand_centroids(n_centroids=180, seed=42)

    assert len(stores) == 16
    assert len(centroids) == 180

    # Geographic bounds check
    assert stores["lat"].between(LAT_BOUNDS[0], LAT_BOUNDS[1]).all()
    assert stores["lon"].between(LON_BOUNDS[0], LON_BOUNDS[1]).all()
    assert centroids["lat"].between(LAT_BOUNDS[0], LAT_BOUNDS[1]).all()
    assert centroids["lon"].between(LON_BOUNDS[0], LON_BOUNDS[1]).all()

    # Zero self-distance and symmetry
    d_self = haversine_km(
        stores["lat"].to_numpy(),
        stores["lon"].to_numpy(),
        stores["lat"].to_numpy(),
        stores["lon"].to_numpy(),
    )
    assert np.allclose(d_self, 0.0, atol=1e-9)

    krm = stores[stores["store_name"] == "Koramangala"].iloc[0]
    ind = stores[stores["store_name"] == "Indiranagar"].iloc[0]
    d_ab = float(haversine_km(krm["lat"], krm["lon"], ind["lat"], ind["lon"]))
    d_ba = float(haversine_km(ind["lat"], ind["lon"], krm["lat"], krm["lon"]))
    assert np.isclose(d_ab, d_ba, atol=1e-9)
    assert 4.5 <= d_ab <= 6.0


def test_ckdtree_nearest_assignment_and_peak_offpeak_divergence() -> None:
    """Verify cKDTree assignment, peak vs off-peak ETA divergence, and <=1.8 km overlap."""
    catchment = analyze_catchment(n_centroids=180, seed=42)
    centroids = catchment.centroids_df
    stores = catchment.stores_df
    tree = build_store_kdtree(stores)

    assert tree.n == 16
    assert np.isclose(stores["peak_speed_kmh"].mean(), PEAK_SPEED_KMH, atol=0.05)
    assert np.isclose(stores["offpeak_speed_kmh"].mean(), OFFPEAK_SPEED_KMH, atol=0.05)

    # Peak ETAs (14.5 km/h) must strictly exceed Off-Peak ETAs (24.0 km/h)
    assert (centroids["peak_eta_min"] > centroids["offpeak_eta_min"]).all()
    assert catchment.metrics["mean_eta_divergence_min"] > 2.0

    # Traffic-adjusted assignment should diverge from naive straight-line on congested corridors
    assert catchment.metrics["reassigned_vs_naive_count"] >= 1
    assert catchment.metrics["underserved_centroids_peak"] > catchment.metrics["underserved_centroids_offpeak"]

    # Cannibalization <= 1.8 km overlap detected
    assert catchment.metrics["cannibalized_store_pairs_count"] >= 1
    assert catchment.metrics["cannibalized_centroids_count"] >= 1
    for pair in catchment.cannibalized_pairs:
        assert pair["distance_km"] <= CANNIBALIZATION_RADIUS_KM


def test_smart_batching_lowers_rider_cost_per_order() -> None:
    """Verify 3-min <=600m smart batching lowers rider trips and cost/order vs immediate."""
    catchment = analyze_catchment(n_centroids=180, seed=42)
    orders_df = generate_peak_orders(catchment, n_orders=3000, seed=42)

    imm = simulate_dispatch_policy(orders_df, fleet_size=180, policy="immediate")
    bat = simulate_dispatch_policy(orders_df, fleet_size=180, policy="smart_batch")

    assert bat.batched_orders > 0
    assert bat.total_trips < imm.total_trips
    assert bat.rider_cost_per_order_inr < imm.rider_cost_per_order_inr
    assert bat.total_distance_km < imm.total_distance_km


def test_pareto_fleet_monotonicity() -> None:
    """Verify <15 min SLA attainment increases monotonically across 120-260 active riders."""
    catchment = analyze_catchment(n_centroids=180, seed=42)
    orders_df = generate_peak_orders(catchment, n_orders=4000, seed=42)
    sweep_df = run_fleet_pareto_sweep(orders_df, fleet_sizes=DEFAULT_FLEET_SIZES)

    for policy in ("immediate", "smart_batch"):
        sub = sweep_df[sweep_df["policy"] == policy].sort_values("fleet_size")
        slas = sub["sla_15min_pct"].to_numpy()
        assert np.all(np.diff(slas) >= -1e-9), f"Non-monotonic SLA for {policy}: {slas}"
        assert slas[-1] > slas[0]

        # Cost per order lower for smart_batch at every fleet size
    imm = sweep_df[sweep_df["policy"] == "immediate"].sort_values("fleet_size")
    bat = sweep_df[sweep_df["policy"] == "smart_batch"].sort_values("fleet_size")
    assert (bat["rider_cost_per_order_inr"].to_numpy() < imm["rider_cost_per_order_inr"].to_numpy()).all()
