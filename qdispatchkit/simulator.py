"""Discrete-event Monte Carlo simulator for quick-commerce dark-store rider dispatch."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from qdispatchkit.geospatial import (
    LAT_BOUNDS,
    LON_BOUNDS,
    ROAD_CIRCUITY_FACTOR,
    SLA_THRESHOLD_MIN,
    CatchmentSummary,
    haversine_km,
)

NUM_PEAK_ORDERS = 12_000
NUM_PEAK_SESSIONS = 12  # 12 evening peak windows (19:00-21:00) x 1,000 orders = 12,000 orders
PEAK_WINDOW_SEC = 7200.0  # 19:00 - 21:00 (2 hours per session)
PREP_MIN_LOW = 2.5
PREP_MIN_HIGH = 4.5
BATCH_WINDOW_SEC = 180.0  # 3-minute batching window
BATCH_PROXIMITY_KM = 0.60  # <= 600 m dropoff proximity
SECOND_DROP_HANDOVER_SEC = 45.0
DEFAULT_FLEET_SIZES = [120, 140, 160, 180, 200, 220, 240, 260]

# Bengaluru quick-commerce peak rider cost parameters (INR)
RIDER_SHIFT_COST_INR = 115.0  # 2-hr peak shift fixed retainer per active rider per session
TRIP_BASE_PAYOUT_INR = 22.0
DISTANCE_RATE_INR_PER_KM = 5.5


@dataclass
class DispatchResult:
    """Aggregated KPIs for a single policy + fleet size simulation run."""

    policy: str
    fleet_size: int
    total_orders: int
    total_trips: int
    batched_orders: int
    batch_rate_pct: float
    sla_15min_pct: float
    mean_delivery_min: float
    p90_delivery_min: float
    mean_queue_wait_min: float
    rider_utilization_pct: float
    total_distance_km: float
    total_cost_inr: float
    rider_cost_per_order_inr: float


def generate_peak_orders(
    catchment: CatchmentSummary,
    n_orders: int = NUM_PEAK_ORDERS,
    n_sessions: int = NUM_PEAK_SESSIONS,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate 12,000 peak-hour hyperlocal orders across evening peak sessions."""
    rng = np.random.default_rng(seed + 101)
    centroids = catchment.centroids_df
    stores = catchment.stores_df

    weights = centroids["demand_weight"].to_numpy()
    weights = weights / weights.sum()
    c_indices = rng.choice(len(centroids), size=n_orders, p=weights)

    store_indices = centroids["peak_store_idx"].to_numpy()[c_indices]
    store_lats = stores["lat"].to_numpy()[store_indices]
    store_lons = stores["lon"].to_numpy()[store_indices]
    store_speeds = stores["peak_speed_kmh"].to_numpy()[store_indices]

    # Intra-ward micro-jitter (~260m std) clipped to Bengaluru bounds
    drop_lats = np.clip(
        centroids["lat"].to_numpy()[c_indices] + rng.normal(0.0, 0.0023, size=n_orders),
        LAT_BOUNDS[0],
        LAT_BOUNDS[1],
    )
    drop_lons = np.clip(
        centroids["lon"].to_numpy()[c_indices] + rng.normal(0.0, 0.0025, size=n_orders),
        LON_BOUNDS[0],
        LON_BOUNDS[1],
    )

    # Assign orders evenly across peak-hour sessions (19:00-21:00)
    session_ids = np.arange(n_orders, dtype=int) % n_sessions
    arrivals = np.empty(n_orders, dtype=float)
    for s_id in range(n_sessions):
        mask = session_ids == s_id
        cnt = int(mask.sum())
        n_uniform = int(round(0.70 * cnt))
        n_surge = cnt - n_uniform
        u_times = rng.uniform(0.0, PEAK_WINDOW_SEC, size=n_uniform)
        s_times = np.clip(
            rng.normal(PEAK_WINDOW_SEC * 0.50, 1200.0, size=n_surge),
            0.0,
            PEAK_WINDOW_SEC,
        )
        arrivals[mask] = np.concatenate([u_times, s_times])

    prep_min = rng.uniform(PREP_MIN_LOW, PREP_MIN_HIGH, size=n_orders)
    prep_sec = prep_min * 60.0
    ready_sec = arrivals + prep_sec

    straight_km = haversine_km(store_lats, store_lons, drop_lats, drop_lons)
    road_km = np.maximum(0.25, straight_km * ROAD_CIRCUITY_FACTOR)

    rider_speed_kmh = np.clip(
        store_speeds + rng.normal(0.0, 1.35, size=n_orders), 9.5, 21.0
    )

    dlat = drop_lats - store_lats
    dlon = drop_lons - store_lons

    orders_df = pd.DataFrame(
        {
            "order_id": np.arange(n_orders, dtype=int),
            "session_id": session_ids,
            "centroid_idx": c_indices,
            "store_idx": store_indices,
            "store_lat": store_lats,
            "store_lon": store_lons,
            "drop_lat": drop_lats,
            "drop_lon": drop_lons,
            "dlat": dlat,
            "dlon": dlon,
            "arrival_sec": arrivals,
            "prep_sec": prep_sec,
            "ready_sec": ready_sec,
            "straight_km": straight_km,
            "road_km": road_km,
            "rider_speed_kmh": rider_speed_kmh,
        }
    ).sort_values(["session_id", "arrival_sec"]).reset_index(drop=True)
    return orders_df


def _allocate_riders_per_store(
    store_indices: np.ndarray, n_stores: int, fleet_size: int
) -> np.ndarray:
    """Allocate active riders across the 16 dark stores proportionally to peak order share."""
    counts = np.bincount(store_indices, minlength=n_stores).astype(float)
    min_per_store = max(2, fleet_size // (n_stores * 3))
    remaining = max(0, fleet_size - min_per_store * n_stores)

    alloc = np.full(n_stores, min_per_store, dtype=int)
    if remaining > 0 and counts.sum() > 0:
        raw_extra = (counts / counts.sum()) * remaining
        floor_extra = np.floor(raw_extra).astype(int)
        alloc += floor_extra
        leftover = remaining - int(floor_extra.sum())
        if leftover > 0:
            top_idx = np.argsort(-(raw_extra - floor_extra))[:leftover]
            alloc[top_idx] += 1
    return alloc


def _build_store_batches(
    store_orders: pd.DataFrame,
    batch_window_sec: float,
    batch_proximity_km: float,
) -> List[Tuple[int, ...]]:
    """Form co-directional batches within <= 180s and <= 600m dropoff proximity."""
    n = len(store_orders)
    if n == 0:
        return []

    ready = store_orders["ready_sec"].to_numpy()
    d_lat = store_orders["drop_lat"].to_numpy()
    d_lon = store_orders["drop_lon"].to_numpy()
    v_lat = store_orders["dlat"].to_numpy()
    v_lon = store_orders["dlon"].to_numpy()
    s_km = store_orders["straight_km"].to_numpy()

    used = np.zeros(n, dtype=bool)
    batches: List[Tuple[int, ...]] = []

    for i in range(n):
        if used[i]:
            continue
        used[i] = True
        best_j = -1
        best_dist = batch_proximity_km + 1e-9

        limit_time = ready[i] + batch_window_sec
        j = i + 1
        while j < n and ready[j] <= limit_time:
            if not used[j]:
                drop_sep = float(haversine_km(d_lat[i], d_lon[i], d_lat[j], d_lon[j]))
                if drop_sep <= batch_proximity_km:
                    if s_km[i] > 0.5 and s_km[j] > 0.5:
                        norm_i = np.hypot(v_lat[i], v_lon[i])
                        norm_j = np.hypot(v_lat[j], v_lon[j])
                        cos_sim = (v_lat[i] * v_lat[j] + v_lon[i] * v_lon[j]) / (
                            norm_i * norm_j + 1e-12
                        )
                        if cos_sim < 0.5:
                            j += 1
                            continue
                    if drop_sep < best_dist:
                        best_dist = drop_sep
                        best_j = j
            j += 1

        if best_j >= 0:
            used[best_j] = True
            batches.append((i, best_j))
        else:
            batches.append((i,))

    return batches


def simulate_dispatch_policy(
    orders_df: pd.DataFrame,
    fleet_size: int,
    policy: str = "immediate",
    n_stores: int = 16,
    batch_window_sec: float = BATCH_WINDOW_SEC,
    batch_proximity_km: float = BATCH_PROXIMITY_KM,
) -> DispatchResult:
    """Run discrete-event dispatch simulation for one policy and fleet size."""
    if policy not in {"immediate", "smart_batch"}:
        raise ValueError(f"Unsupported dispatch policy: {policy}")

    store_alloc = _allocate_riders_per_store(
        orders_df["store_idx"].to_numpy(), n_stores=n_stores, fleet_size=fleet_size
    )
    sessions = (
        sorted(orders_df["session_id"].unique())
        if "session_id" in orders_df.columns
        else [0]
    )

    delivery_durations_min: List[float] = []
    queue_waits_min: List[float] = []
    total_trips = 0
    batched_orders = 0
    total_distance_km = 0.0
    total_busy_rider_sec = 0.0

    for sess_id in sessions:
        sess_df = (
            orders_df[orders_df["session_id"] == sess_id]
            if "session_id" in orders_df.columns
            else orders_df
        )
        for store_id in range(n_stores):
            sub = sess_df[sess_df["store_idx"] == store_id].sort_values("ready_sec")
            if sub.empty:
                continue

            n_riders = int(store_alloc[store_id])
            rider_heap: List[float] = [0.0] * n_riders
            heapq.heapify(rider_heap)

            arrival_arr = sub["arrival_sec"].to_numpy()
            ready_arr = sub["ready_sec"].to_numpy()
            road_arr = sub["road_km"].to_numpy()
            speed_arr = sub["rider_speed_kmh"].to_numpy()
            dlat_arr = sub["drop_lat"].to_numpy()
            dlon_arr = sub["drop_lon"].to_numpy()

            if policy == "immediate":
                for idx in range(len(sub)):
                    free_sec = heapq.heappop(rider_heap)
                    ready_sec = float(ready_arr[idx])
                    dispatch_sec = max(ready_sec, free_sec)
                    wait_sec = max(0.0, free_sec - ready_sec)

                    one_way_km = float(road_arr[idx])
                    speed_km_s = float(speed_arr[idx]) / 3600.0
                    one_way_sec = one_way_km / speed_km_s
                    return_sec = one_way_km / (speed_km_s * 1.05)

                    delivered_sec = dispatch_sec + one_way_sec
                    busy_sec = one_way_sec + return_sec
                    heapq.heappush(rider_heap, dispatch_sec + busy_sec)

                    delivery_durations_min.append(
                        (delivered_sec - float(arrival_arr[idx])) / 60.0
                    )
                    queue_waits_min.append(wait_sec / 60.0)
                    total_trips += 1
                    total_distance_km += 2.0 * one_way_km
                    total_busy_rider_sec += busy_sec
            else:
                batches = _build_store_batches(
                    sub,
                    batch_window_sec=batch_window_sec,
                    batch_proximity_km=batch_proximity_km,
                )
                batch_records = []
                for grp in batches:
                    if len(grp) == 1:
                        i = grp[0]
                        slack_wait = min(
                            batch_window_sec,
                            max(
                                20.0,
                                (SLA_THRESHOLD_MIN - 2.0) * 60.0
                                - (ready_arr[i] - arrival_arr[i])
                                - (road_arr[i] / (speed_arr[i] / 3600.0)),
                            ),
                        )
                        batch_ready = float(ready_arr[i]) + slack_wait
                    else:
                        i, j = grp
                        batch_ready = max(float(ready_arr[i]), float(ready_arr[j]))
                    batch_records.append((batch_ready, grp))

                batch_records.sort(key=lambda x: x[0])

                for batch_ready, grp in batch_records:
                    free_sec = heapq.heappop(rider_heap)
                    dispatch_sec = max(batch_ready, free_sec)

                    if len(grp) == 1:
                        i = grp[0]
                        one_way_km = float(road_arr[i])
                        speed_km_s = float(speed_arr[i]) / 3600.0
                        one_way_sec = one_way_km / speed_km_s
                        return_sec = one_way_km / (speed_km_s * 1.05)

                        delivered_sec = dispatch_sec + one_way_sec
                        busy_sec = one_way_sec + return_sec
                        heapq.heappush(rider_heap, dispatch_sec + busy_sec)

                        delivery_durations_min.append(
                            (delivered_sec - float(arrival_arr[i])) / 60.0
                        )
                        queue_waits_min.append(max(0.0, free_sec - batch_ready) / 60.0)
                        total_trips += 1
                        total_distance_km += 2.0 * one_way_km
                        total_busy_rider_sec += busy_sec
                    else:
                        i, j = grp
                        if road_arr[i] <= road_arr[j]:
                            first, second = i, j
                        else:
                            first, second = j, i

                        leg1_km = float(road_arr[first])
                        hop_km = max(
                            0.10,
                            float(
                                haversine_km(
                                    dlat_arr[first],
                                    dlon_arr[first],
                                    dlat_arr[second],
                                    dlon_arr[second],
                                )
                            )
                            * ROAD_CIRCUITY_FACTOR,
                        )
                        return_km = float(road_arr[second])

                        trip_speed_km_s = float(
                            0.5 * (speed_arr[first] + speed_arr[second])
                        ) / 3600.0

                        leg1_sec = leg1_km / trip_speed_km_s
                        hop_sec = (hop_km / trip_speed_km_s) + SECOND_DROP_HANDOVER_SEC
                        return_sec = return_km / (trip_speed_km_s * 1.05)

                        deliv1_sec = dispatch_sec + leg1_sec
                        deliv2_sec = deliv1_sec + hop_sec
                        busy_sec = leg1_sec + hop_sec + return_sec
                        heapq.heappush(rider_heap, dispatch_sec + busy_sec)

                        delivery_durations_min.append(
                            (deliv1_sec - float(arrival_arr[first])) / 60.0
                        )
                        delivery_durations_min.append(
                            (deliv2_sec - float(arrival_arr[second])) / 60.0
                        )
                        wait_min = max(0.0, free_sec - batch_ready) / 60.0
                        queue_waits_min.extend([wait_min, wait_min])
                        total_trips += 1
                        batched_orders += 2
                        total_distance_km += leg1_km + hop_km + return_km
                        total_busy_rider_sec += busy_sec

    deliv_arr = np.asarray(delivery_durations_min, dtype=float)
    wait_arr = np.asarray(queue_waits_min, dtype=float)
    n_orders = len(deliv_arr)
    n_sessions = max(1, len(sessions))

    sla_15min_pct = float(np.mean(deliv_arr <= SLA_THRESHOLD_MIN) * 100.0)
    total_cost_inr = (
        fleet_size * RIDER_SHIFT_COST_INR * n_sessions
        + total_trips * TRIP_BASE_PAYOUT_INR
        + total_distance_km * DISTANCE_RATE_INR_PER_KM
    )
    cost_per_order = total_cost_inr / n_orders
    utilization_pct = min(
        100.0, (total_busy_rider_sec / (fleet_size * PEAK_WINDOW_SEC * n_sessions)) * 100.0
    )

    return DispatchResult(
        policy=policy,
        fleet_size=int(fleet_size),
        total_orders=int(n_orders),
        total_trips=int(total_trips),
        batched_orders=int(batched_orders),
        batch_rate_pct=round(float(batched_orders / n_orders * 100.0), 2),
        sla_15min_pct=round(sla_15min_pct, 2),
        mean_delivery_min=round(float(np.mean(deliv_arr)), 2),
        p90_delivery_min=round(float(np.percentile(deliv_arr, 90)), 2),
        mean_queue_wait_min=round(float(np.mean(wait_arr)), 2),
        rider_utilization_pct=round(float(utilization_pct), 2),
        total_distance_km=round(float(total_distance_km), 1),
        total_cost_inr=round(float(total_cost_inr), 2),
        rider_cost_per_order_inr=round(float(cost_per_order), 2),
    )


def run_fleet_pareto_sweep(
    orders_df: pd.DataFrame,
    fleet_sizes: Sequence[int] = DEFAULT_FLEET_SIZES,
    n_stores: int = 16,
) -> pd.DataFrame:
    """Sweep fleet sizes across Immediate vs 3-Minute Smart Batching policies."""
    rows: List[Dict[str, object]] = []
    for fleet in fleet_sizes:
        for policy in ("immediate", "smart_batch"):
            res = simulate_dispatch_policy(
                orders_df=orders_df,
                fleet_size=int(fleet),
                policy=policy,
                n_stores=n_stores,
            )
            rows.append(res.__dict__)
    return pd.DataFrame(rows)
