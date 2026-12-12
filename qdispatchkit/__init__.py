"""Bengaluru quick-commerce dark-store catchment and rider dispatch simulator."""

from qdispatchkit.geospatial import (
    CANNIBALIZATION_RADIUS_KM,
    OFFPEAK_SPEED_KMH,
    PEAK_SPEED_KMH,
    ROAD_CIRCUITY_FACTOR,
    SLA_THRESHOLD_MIN,
    analyze_catchment,
    build_store_kdtree,
    generate_demand_centroids,
    get_bengaluru_dark_stores,
    haversine_km,
)
from qdispatchkit.simulator import (
    BATCH_PROXIMITY_KM,
    BATCH_WINDOW_SEC,
    DEFAULT_FLEET_SIZES,
    NUM_PEAK_ORDERS,
    generate_peak_orders,
    run_fleet_pareto_sweep,
    simulate_dispatch_policy,
)

__all__ = [
    "BATCH_PROXIMITY_KM",
    "BATCH_WINDOW_SEC",
    "CANNIBALIZATION_RADIUS_KM",
    "DEFAULT_FLEET_SIZES",
    "NUM_PEAK_ORDERS",
    "OFFPEAK_SPEED_KMH",
    "PEAK_SPEED_KMH",
    "ROAD_CIRCUITY_FACTOR",
    "SLA_THRESHOLD_MIN",
    "analyze_catchment",
    "build_store_kdtree",
    "generate_demand_centroids",
    "generate_peak_orders",
    "get_bengaluru_dark_stores",
    "haversine_km",
    "run_fleet_pareto_sweep",
    "simulate_dispatch_policy",
]
