"""Geospatial catchment, Haversine/cKDTree assignment, and cannibalization analysis for Bengaluru."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0
PEAK_SPEED_KMH = 14.5
OFFPEAK_SPEED_KMH = 24.0
ROAD_CIRCUITY_FACTOR = 1.28
BASE_PICKER_PREP_MIN = 3.5
SLA_THRESHOLD_MIN = 15.0
CANNIBALIZATION_RADIUS_KM = 1.8

LAT_BOUNDS = (12.83, 13.08)
LON_BOUNDS = (77.49, 77.75)


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray | float:
    """Compute vectorized great-circle Haversine distance in kilometers."""
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_KM * c


def _latlon_to_ecef_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Convert geographic lat/lon degrees into 3D spherical Cartesian km coordinates."""
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    cos_lat = np.cos(lat_rad)
    x = EARTH_RADIUS_KM * cos_lat * np.cos(lon_rad)
    y = EARTH_RADIUS_KM * cos_lat * np.sin(lon_rad)
    z = EARTH_RADIUS_KM * np.sin(lat_rad)
    return np.column_stack([x, y, z])


def get_bengaluru_dark_stores() -> pd.DataFrame:
    """Return the 16 Bengaluru dark stores with corridor-calibrated traffic multipliers."""
    raw_stores = [
        ("DS-01", "Koramangala", 12.9352, 77.6245, 0.92, 0.98, "South-East CBD"),
        ("DS-02", "Indiranagar", 12.9784, 77.6408, 0.94, 1.00, "East Core"),
        ("DS-03", "HSR Layout", 12.9121, 77.6446, 0.98, 1.00, "South-East Tech"),
        ("DS-04", "Whitefield", 12.9698, 77.7460, 0.92, 1.02, "ITPL East"),
        ("DS-05", "Electronic City", 12.8452, 77.6602, 1.06, 1.05, "South Outer"),
        ("DS-06", "Jayanagar", 12.9299, 77.5838, 1.03, 1.00, "South Core"),
        ("DS-07", "Bellandur", 12.9260, 77.6762, 0.85, 0.96, "ORR Congestion"),
        ("DS-08", "Marathahalli", 12.9592, 77.6974, 0.88, 0.97, "ORR East"),
        ("DS-09", "Yelahanka", 13.0745, 77.5963, 1.11, 1.06, "North Outer"),
        ("DS-10", "Malleswaram", 13.0031, 77.5643, 1.03, 1.00, "North-West Core"),
        ("DS-11", "JP Nagar", 12.9063, 77.5857, 1.04, 1.00, "South Residential"),
        ("DS-12", "Rajajinagar", 12.9965, 77.5520, 1.04, 1.00, "West Core"),
        ("DS-13", "BTM", 12.9235, 77.6155, 0.95, 0.98, "South-Central"),
        ("DS-14", "Hebbal", 13.0358, 77.5970, 1.05, 1.04, "North Corridor"),
        ("DS-15", "Kalyan Nagar", 13.0280, 77.6408, 1.03, 1.02, "North-East"),
        ("DS-16", "Sarjapur", 12.9110, 77.6905, 0.99, 1.02, "South-East Outer"),
    ]
    df = pd.DataFrame(
        raw_stores,
        columns=[
            "store_id",
            "store_name",
            "lat",
            "lon",
            "raw_peak_mult",
            "raw_offpeak_mult",
            "corridor",
        ],
    )
    # Normalize multipliers so mean fleet speed equals exact benchmark speeds
    df["peak_speed_kmh"] = PEAK_SPEED_KMH * (
        df["raw_peak_mult"] / df["raw_peak_mult"].mean()
    )
    df["offpeak_speed_kmh"] = OFFPEAK_SPEED_KMH * (
        df["raw_offpeak_mult"] / df["raw_offpeak_mult"].mean()
    )
    return df.drop(columns=["raw_peak_mult", "raw_offpeak_mult"])


def generate_demand_centroids(
    n_centroids: int = 180, seed: int = 42
) -> pd.DataFrame:
    """Generate 180 Bengaluru ward/pincode demand centroids within realistic city bounds."""
    rng = np.random.default_rng(seed)
    stores = get_bengaluru_dark_stores()

    # Mix: 82% clustered around Bengaluru dark-store hyperlocal wards, 18% outer transition grid
    n_clustered = int(round(0.82 * n_centroids))
    n_uniform = n_centroids - n_clustered

    anchor_idx = rng.integers(0, len(stores), size=n_clustered)
    cluster_lats = stores["lat"].to_numpy()[anchor_idx] + rng.normal(
        0.0, 0.0135, size=n_clustered
    )
    cluster_lons = stores["lon"].to_numpy()[anchor_idx] + rng.normal(
        0.0, 0.0145, size=n_clustered
    )

    uniform_lats = rng.uniform(LAT_BOUNDS[0] + 0.006, LAT_BOUNDS[1] - 0.006, size=n_uniform)
    uniform_lons = rng.uniform(LON_BOUNDS[0] + 0.006, LON_BOUNDS[1] - 0.006, size=n_uniform)

    lats = np.clip(
        np.concatenate([cluster_lats, uniform_lats]),
        LAT_BOUNDS[0] + 0.002,
        LAT_BOUNDS[1] - 0.002,
    )
    lons = np.clip(
        np.concatenate([cluster_lons, uniform_lons]),
        LON_BOUNDS[0] + 0.002,
        LON_BOUNDS[1] - 0.002,
    )

    # Demand density higher near central/tech corridors, lower on outer fringe
    center_lat, center_lon = 12.955, 77.625
    dist_from_cbd = haversine_km(lats, lons, center_lat, center_lon)
    base_demand = 95.0 * np.exp(-0.085 * dist_from_cbd) + rng.uniform(18.0, 52.0, size=n_centroids)
    demand_weights = base_demand / base_demand.sum()

    ward_ids = [f"BLR-W{idx + 1:03d}" for idx in range(n_centroids)]
    return pd.DataFrame(
        {
            "centroid_id": ward_ids,
            "lat": lats,
            "lon": lons,
            "demand_weight": demand_weights,
            "est_peak_orders": np.round(demand_weights * 12000).astype(int),
        }
    )


def build_store_kdtree(stores_df: pd.DataFrame) -> cKDTree:
    """Build a scipy.spatial.cKDTree over dark-store 3D spherical coordinates."""
    coords_3d = _latlon_to_ecef_km(
        stores_df["lat"].to_numpy(), stores_df["lon"].to_numpy()
    )
    return cKDTree(coords_3d)


def compute_speed_matrices(
    centroids_df: pd.DataFrame, stores_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (N_centroids x N_stores) peak and off-peak effective speed matrices (km/h)."""
    n_c = len(centroids_df)
    n_s = len(stores_df)
    c_lats = centroids_df["lat"].to_numpy()[:, None]
    c_lons = centroids_df["lon"].to_numpy()[:, None]
    s_lats = stores_df["lat"].to_numpy()[None, :]
    s_lons = stores_df["lon"].to_numpy()[None, :]

    dist_matrix = haversine_km(c_lats, c_lons, s_lats, s_lons)

    # Outer Ring Road & CBD congestion penalty varies smoothly with centroid proximity to Bellandur/CBD
    cbd_dist = haversine_km(c_lats, c_lons, 12.945, 77.645)
    centroid_congestion_peak = np.where(cbd_dist < 4.5, 0.94, np.where(cbd_dist < 8.5, 1.00, 1.06))
    centroid_congestion_offpeak = np.where(cbd_dist < 4.5, 0.98, 1.01)

    store_peak = stores_df["peak_speed_kmh"].to_numpy()[None, :]
    store_offpeak = stores_df["offpeak_speed_kmh"].to_numpy()[None, :]

    # Slight distance speed gain on longer arterial stretches
    arterial_factor = 1.0 + 0.025 * np.tanh((dist_matrix - 2.0) / 2.5)

    peak_matrix = np.broadcast_to(
        store_peak * centroid_congestion_peak * arterial_factor, (n_c, n_s)
    ).copy()
    offpeak_matrix = np.broadcast_to(
        store_offpeak * centroid_congestion_offpeak * arterial_factor, (n_c, n_s)
    ).copy()

    # Re-center grand means cleanly on 14.5 km/h (peak) and 24.0 km/h (off-peak)
    peak_matrix *= PEAK_SPEED_KMH / peak_matrix.mean()
    offpeak_matrix *= OFFPEAK_SPEED_KMH / offpeak_matrix.mean()
    return peak_matrix, offpeak_matrix


@dataclass
class CatchmentSummary:
    """Structured geospatial catchment, traffic-divergence, and cannibalization summary."""

    stores_df: pd.DataFrame
    centroids_df: pd.DataFrame
    dist_matrix_km: np.ndarray
    peak_eta_matrix_min: np.ndarray
    offpeak_eta_matrix_min: np.ndarray
    cannibalized_pairs: List[Dict[str, object]]
    metrics: Dict[str, object]


def analyze_catchment(
    n_centroids: int = 180,
    seed: int = 42,
    k_candidates: int = 5,
) -> CatchmentSummary:
    """Assign demand centroids using cKDTree shortlist + traffic-adjusted speed matrices."""
    stores_df = get_bengaluru_dark_stores()
    centroids_df = generate_demand_centroids(n_centroids=n_centroids, seed=seed)
    tree = build_store_kdtree(stores_df)

    c_ecef = _latlon_to_ecef_km(
        centroids_df["lat"].to_numpy(), centroids_df["lon"].to_numpy()
    )
    _, candidate_indices = tree.query(c_ecef, k=min(k_candidates, len(stores_df)))

    c_lats = centroids_df["lat"].to_numpy()[:, None]
    c_lons = centroids_df["lon"].to_numpy()[:, None]
    s_lats = stores_df["lat"].to_numpy()[None, :]
    s_lons = stores_df["lon"].to_numpy()[None, :]

    dist_matrix_km = haversine_km(c_lats, c_lons, s_lats, s_lons)
    peak_speed_mat, offpeak_speed_mat = compute_speed_matrices(centroids_df, stores_df)

    road_km_mat = dist_matrix_km * ROAD_CIRCUITY_FACTOR
    peak_eta_mat = BASE_PICKER_PREP_MIN + (road_km_mat / peak_speed_mat) * 60.0
    offpeak_eta_mat = BASE_PICKER_PREP_MIN + (road_km_mat / offpeak_speed_mat) * 60.0

    # Naive straight-line cKDTree nearest store (first neighbor from k-d tree)
    naive_store_idx = candidate_indices[:, 0]

    # Traffic-adjusted assignment among cKDTree candidate shortlist
    row_idx = np.arange(len(centroids_df))[:, None]
    cand_peak_etas = peak_eta_mat[row_idx, candidate_indices]
    cand_offpeak_etas = offpeak_eta_mat[row_idx, candidate_indices]

    peak_best_local = np.argmin(cand_peak_etas, axis=1)
    offpeak_best_local = np.argmin(cand_offpeak_etas, axis=1)

    peak_store_idx = candidate_indices[np.arange(len(centroids_df)), peak_best_local]
    offpeak_store_idx = candidate_indices[np.arange(len(centroids_df)), offpeak_best_local]

    assigned_peak_eta = peak_eta_mat[np.arange(len(centroids_df)), peak_store_idx]
    assigned_offpeak_eta = offpeak_eta_mat[np.arange(len(centroids_df)), offpeak_store_idx]
    assigned_peak_dist_km = dist_matrix_km[np.arange(len(centroids_df)), peak_store_idx]
    naive_dist_km = dist_matrix_km[np.arange(len(centroids_df)), naive_store_idx]

    # Overlapping dark-store cannibalization (<= 1.8 km overlap)
    stores_within_overlap = np.sum(dist_matrix_km <= CANNIBALIZATION_RADIUS_KM, axis=1)
    is_cannibalized_centroid = stores_within_overlap >= 2

    store_pair_dists = haversine_km(
        stores_df["lat"].to_numpy()[:, None],
        stores_df["lon"].to_numpy()[:, None],
        stores_df["lat"].to_numpy()[None, :],
        stores_df["lon"].to_numpy()[None, :],
    )
    cannibalized_pairs: List[Dict[str, object]] = []
    for i in range(len(stores_df)):
        for j in range(i + 1, len(stores_df)):
            if store_pair_dists[i, j] <= CANNIBALIZATION_RADIUS_KM:
                cannibalized_pairs.append(
                    {
                        "store_a": stores_df.iloc[i]["store_name"],
                        "store_b": stores_df.iloc[j]["store_name"],
                        "distance_km": round(float(store_pair_dists[i, j]), 3),
                    }
                )

    is_underserved_peak = assigned_peak_eta > SLA_THRESHOLD_MIN
    is_underserved_offpeak = assigned_offpeak_eta > SLA_THRESHOLD_MIN
    reassigned_vs_naive = peak_store_idx != naive_store_idx

    enriched = centroids_df.copy()
    enriched["naive_store_idx"] = naive_store_idx
    enriched["naive_store_name"] = stores_df["store_name"].to_numpy()[naive_store_idx]
    enriched["peak_store_idx"] = peak_store_idx
    enriched["peak_store_name"] = stores_df["store_name"].to_numpy()[peak_store_idx]
    enriched["offpeak_store_idx"] = offpeak_store_idx
    enriched["offpeak_store_name"] = stores_df["store_name"].to_numpy()[offpeak_store_idx]
    enriched["naive_dist_km"] = naive_dist_km
    enriched["peak_dist_km"] = assigned_peak_dist_km
    enriched["peak_eta_min"] = assigned_peak_eta
    enriched["offpeak_eta_min"] = assigned_offpeak_eta
    enriched["eta_divergence_min"] = assigned_peak_eta - assigned_offpeak_eta
    enriched["is_underserved_peak"] = is_underserved_peak
    enriched["is_underserved_offpeak"] = is_underserved_offpeak
    enriched["stores_within_1_8km"] = stores_within_overlap
    enriched["is_cannibalized"] = is_cannibalized_centroid
    enriched["reassigned_vs_naive"] = reassigned_vs_naive

    demand_weights = enriched["demand_weight"].to_numpy()
    metrics: Dict[str, object] = {
        "n_dark_stores": int(len(stores_df)),
        "n_demand_centroids": int(len(enriched)),
        "peak_speed_kmh": PEAK_SPEED_KMH,
        "offpeak_speed_kmh": OFFPEAK_SPEED_KMH,
        "road_circuity_factor": ROAD_CIRCUITY_FACTOR,
        "cannibalization_radius_km": CANNIBALIZATION_RADIUS_KM,
        "underserved_centroids_peak": int(is_underserved_peak.sum()),
        "underserved_centroids_peak_pct": round(float(is_underserved_peak.mean() * 100.0), 2),
        "underserved_demand_peak_pct": round(
            float(demand_weights[is_underserved_peak].sum() * 100.0), 2
        ),
        "underserved_centroids_offpeak": int(is_underserved_offpeak.sum()),
        "underserved_centroids_offpeak_pct": round(
            float(is_underserved_offpeak.mean() * 100.0), 2
        ),
        "mean_peak_eta_min": round(float(assigned_peak_eta.mean()), 2),
        "mean_offpeak_eta_min": round(float(assigned_offpeak_eta.mean()), 2),
        "mean_eta_divergence_min": round(
            float((assigned_peak_eta - assigned_offpeak_eta).mean()), 2
        ),
        "p90_peak_eta_min": round(float(np.percentile(assigned_peak_eta, 90)), 2),
        "p90_offpeak_eta_min": round(float(np.percentile(assigned_offpeak_eta, 90)), 2),
        "reassigned_vs_naive_count": int(reassigned_vs_naive.sum()),
        "reassigned_vs_naive_pct": round(float(reassigned_vs_naive.mean() * 100.0), 2),
        "cannibalized_store_pairs_count": int(len(cannibalized_pairs)),
        "cannibalized_store_pairs": cannibalized_pairs,
        "cannibalized_centroids_count": int(is_cannibalized_centroid.sum()),
        "cannibalized_centroids_pct": round(
            float(is_cannibalized_centroid.mean() * 100.0), 2
        ),
        "cannibalized_demand_pct": round(
            float(demand_weights[is_cannibalized_centroid].sum() * 100.0), 2
        ),
    }

    return CatchmentSummary(
        stores_df=stores_df,
        centroids_df=enriched,
        dist_matrix_km=dist_matrix_km,
        peak_eta_matrix_min=peak_eta_mat,
        offpeak_eta_matrix_min=offpeak_eta_mat,
        cannibalized_pairs=cannibalized_pairs,
        metrics=metrics,
    )
