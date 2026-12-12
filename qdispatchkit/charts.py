"""Publication-quality geospatial and Pareto frontier visualizations (text.parse_math=False)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

from qdispatchkit.geospatial import CANNIBALIZATION_RADIUS_KM, CatchmentSummary

mpl.rcParams["text.parse_math"] = False
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
mpl.rcParams["axes.edgecolor"] = "#CBD5E1"
mpl.rcParams["axes.linewidth"] = 0.9


def _km_to_deg_lat(km: float) -> float:
    return km / 111.32


def _km_to_deg_lon(km: float, lat_deg: float = 12.95) -> float:
    return km / (111.32 * np.cos(np.radians(lat_deg)))


def plot_catchment_and_cannibalization(
    catchment: CatchmentSummary, out_path: Path
) -> None:
    """Plot Bengaluru 16-store catchment zones, >15 min under-served pockets, and <=1.8 km overlap."""
    stores = catchment.stores_df
    centroids = catchment.centroids_df

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=180)
    fig.patch.set_facecolor("white")

    # --- Panel 1: Peak Hour (19-21) Catchment & Under-served (>15 min) Pockets ---
    under = centroids["is_underserved_peak"]
    fast = centroids["peak_eta_min"] <= 11.0
    mid = (~fast) & (~under)

    ax1.scatter(
        centroids.loc[fast, "lon"],
        centroids.loc[fast, "lat"],
        c="#16A34A",
        s=34,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.4,
        label="Core SLA (<= 11 min Peak ETA)",
        zorder=2,
    )
    ax1.scatter(
        centroids.loc[mid, "lon"],
        centroids.loc[mid, "lat"],
        c="#F59E0B",
        s=36,
        alpha=0.82,
        edgecolors="white",
        linewidths=0.4,
        label="Buffer SLA (11 - 15 min Peak ETA)",
        zorder=2,
    )
    ax1.scatter(
        centroids.loc[under, "lon"],
        centroids.loc[under, "lat"],
        c="#DC2626",
        marker="D",
        s=42,
        alpha=0.90,
        edgecolors="#7F1D1D",
        linewidths=0.5,
        label=f"Under-Served (>15 min Peak ETA, n={int(under.sum())})",
        zorder=3,
    )

    # Draw 1.8 km cannibalization circles & dark stores
    rx = _km_to_deg_lon(CANNIBALIZATION_RADIUS_KM)
    ry = _km_to_deg_lat(CANNIBALIZATION_RADIUS_KM)
    for _, row in stores.iterrows():
        ellipse_pts = np.linspace(0, 2 * np.pi, 72)
        ax1.plot(
            row["lon"] + rx * np.cos(ellipse_pts),
            row["lat"] + ry * np.sin(ellipse_pts),
            color="#2563EB",
            alpha=0.26,
            linewidth=1.0,
            linestyle="--",
            zorder=1,
        )

    ax1.scatter(
        stores["lon"],
        stores["lat"],
        c="#0F172A",
        marker="^",
        s=95,
        edgecolors="white",
        linewidths=0.8,
        label="16 Bengaluru Dark Stores (1.8 km ring)",
        zorder=5,
    )

    # Carefully offset store labels to avoid collisions in dense inner Bengaluru
    label_offsets = {
        "Koramangala": (6, 5),
        "BTM": (-32, -11),
        "HSR Layout": (7, -9),
        "Indiranagar": (6, 5),
        "Whitefield": (-42, 6),
        "Electronic City": (6, 5),
        "Jayanagar": (-46, 5),
        "Bellandur": (6, 5),
        "Marathahalli": (6, 5),
        "Yelahanka": (6, -8),
        "Malleswaram": (6, 5),
        "JP Nagar": (-40, -11),
        "Rajajinagar": (-52, -9),
        "Hebbal": (6, 5),
        "Kalyan Nagar": (6, 5),
        "Sarjapur": (6, -9),
    }
    for _, row in stores.iterrows():
        dx, dy = label_offsets.get(row["store_name"], (5, 5))
        ax1.annotate(
            row["store_name"],
            (row["lon"], row["lat"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.72),
            zorder=6,
        )

    ax1.set_title(
        "Peak Hour (19:00-21:00, 14.5 km/h) Catchment & Under-Served Pockets",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax1.set_xlabel("Longitude (deg E)", fontsize=9.5)
    ax1.set_ylabel("Latitude (deg N)", fontsize=9.5)
    ax1.set_xlim(77.485, 77.765)
    ax1.set_ylim(12.825, 13.090)
    ax1.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    # --- Panel 2: Cannibalization Overlap & Peak vs Naive Traffic Reassignment ---
    cann = centroids["is_cannibalized"]
    reassigned = centroids["reassigned_vs_naive"]
    normal = (~cann) & (~reassigned)

    ax2.scatter(
        centroids.loc[normal, "lon"],
        centroids.loc[normal, "lat"],
        c="#94A3B8",
        s=26,
        alpha=0.55,
        label="Single-Store Zone (No Overlap/Shift)",
        zorder=2,
    )
    ax2.scatter(
        centroids.loc[cann, "lon"],
        centroids.loc[cann, "lat"],
        c="#7C3AED",
        s=52,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.5,
        label=f"Cannibalized Pocket (<=1.8 km overlap, n={int(cann.sum())})",
        zorder=3,
    )
    ax2.scatter(
        centroids.loc[reassigned, "lon"],
        centroids.loc[reassigned, "lat"],
        facecolors="none",
        edgecolors="#EA580C",
        s=85,
        linewidths=1.6,
        label=f"Traffic-Matrix Reassigned vs Naive (n={int(reassigned.sum())})",
        zorder=4,
    )

    # Highlight cannibalized dark-store pairs (<= 1.8 km)
    for pair in catchment.cannibalized_pairs:
        s1 = stores[stores["store_name"] == pair["store_a"]].iloc[0]
        s2 = stores[stores["store_name"] == pair["store_b"]].iloc[0]
        ax2.plot(
            [s1["lon"], s2["lon"]],
            [s1["lat"], s2["lat"]],
            color="#DC2626",
            linewidth=2.4,
            zorder=5,
        )

    ax2.scatter(
        stores["lon"],
        stores["lat"],
        c="#0F172A",
        marker="^",
        s=85,
        edgecolors="white",
        linewidths=0.7,
        label="Dark Store Locations",
        zorder=6,
    )

    m = catchment.metrics
    info_text = (
        f"Peak Mean ETA: {m['mean_peak_eta_min']:.2f} min\n"
        f"Off-Peak Mean ETA: {m['mean_offpeak_eta_min']:.2f} min\n"
        f"Traffic Divergence: +{m['mean_eta_divergence_min']:.2f} min\n"
        f"Cannibalized Store Pairs: {m['cannibalized_store_pairs_count']}\n"
        f"Overlap Demand Share: {m['cannibalized_demand_pct']:.1f}%"
    )
    ax2.text(
        0.025,
        0.975,
        info_text,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.45", fc="#F8FAFC", ec="#CBD5E1", alpha=0.94),
        zorder=7,
    )

    ax2.set_title(
        "Cannibalization (<= 1.8 km Overlap) & Peak Traffic Reassignment",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax2.set_xlabel("Longitude (deg E)", fontsize=9.5)
    ax2.set_ylabel("Latitude (deg N)", fontsize=9.5)
    ax2.set_xlim(77.485, 77.765)
    ax2.set_ylim(12.825, 13.090)
    ax2.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Bengaluru Hyperlocal Dark-Store Catchment & Isochrone Diagnostics (16 Stores, 180 Demand Centroids)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pareto_frontier(sweep_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Pareto Frontier: % Orders Delivered <15 Mins (SLA) vs Rider Cost per Order (INR)."""
    imm = sweep_df[sweep_df["policy"] == "immediate"].sort_values("fleet_size")
    bat = sweep_df[sweep_df["policy"] == "smart_batch"].sort_values("fleet_size")

    fig, ax = plt.subplots(figsize=(10.8, 6.8), dpi=180)
    fig.patch.set_facecolor("white")

    ax.plot(
        imm["rider_cost_per_order_inr"],
        imm["sla_15min_pct"],
        marker="o",
        markersize=8.5,
        linewidth=2.5,
        color="#DC2626",
        label="Immediate Single-Order Dispatch (1 order / trip)",
        zorder=3,
    )
    ax.plot(
        bat["rider_cost_per_order_inr"],
        bat["sla_15min_pct"],
        marker="s",
        markersize=8.5,
        linewidth=2.7,
        color="#0D9488",
        label="3-Min Smart Batching (<= 180s & <= 600m co-directional)",
        zorder=4,
    )

    # Annotate fleet size points cleanly with opposite offsets so labels never collide
    for idx, (_, row) in enumerate(imm.iterrows()):
        dx, dy = (6, -11) if idx % 2 == 0 else (-22, 7)
        ax.annotate(
            f"{int(row['fleet_size'])}R",
            (row["rider_cost_per_order_inr"], row["sla_15min_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            color="#991B1B",
            fontweight="bold",
        )

    for idx, (_, row) in enumerate(bat.iterrows()):
        dx, dy = (-24, 7) if idx % 2 == 0 else (6, -11)
        ax.annotate(
            f"{int(row['fleet_size'])}R",
            (row["rider_cost_per_order_inr"], row["sla_15min_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            color="#115E59",
            fontweight="bold",
        )

    # Reference 70% SLA target line (visible if near frontier)
    target_sla = 70.0
    x_min = min(imm["rider_cost_per_order_inr"].min(), bat["rider_cost_per_order_inr"].min()) - 1.5
    x_max = max(imm["rider_cost_per_order_inr"].max(), bat["rider_cost_per_order_inr"].max()) + 1.5
    ax.set_xlim(x_min, x_max)

    y_min = min(imm["sla_15min_pct"].min(), bat["sla_15min_pct"].min()) - 4.0
    y_max = max(imm["sla_15min_pct"].max(), bat["sla_15min_pct"].max()) + 5.0
    ax.set_ylim(y_min, min(100.0, y_max))

    if y_min < target_sla < y_max:
        ax.axhline(target_sla, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.75)
        ax.text(
            x_min + 0.3,
            target_sla + 0.6,
            "70% Peak SLA Target",
            fontsize=8.4,
            color="#475569",
            fontstyle="italic",
        )

    # Highlight mid-fleet savings at 180 riders
    imm_180 = imm[imm["fleet_size"] == 180].iloc[0]
    bat_180 = bat[bat["fleet_size"] == 180].iloc[0]
    cost_save = imm_180["rider_cost_per_order_inr"] - bat_180["rider_cost_per_order_inr"]
    sla_delta = bat_180["sla_15min_pct"] - imm_180["sla_15min_pct"]
    callout = (
        f"180-Rider Benchmark (12,000 Peak Orders):\n"
        f"• Cost Savings: INR {cost_save:.2f} / order "
        f"({cost_save / imm_180['rider_cost_per_order_inr'] * 100:.1f}% lower)\n"
        f"• SLA Gain: {sla_delta:+.2f} pp (<15 min)\n"
        f"• Batch Share: {bat_180['batch_rate_pct']:.1f}% of orders"
    )
    ax.text(
        0.975,
        0.05,
        callout,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.8,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.5", fc="#F0FDFA", ec="#0D9488", alpha=0.95),
    )

    ax.set_title(
        "Pareto Frontier: <15-Min SLA Attainment vs Rider Cost per Order (120-260 Riders)",
        fontsize=12.4,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax.set_xlabel("Rider Cost per Order (INR)", fontsize=10.5)
    ax.set_ylabel("Orders Delivered < 15 Mins (%)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.5, color="#94A3B8")
    ax.legend(loc="upper left", fontsize=9.0, frameon=True, framealpha=0.94)

    fig.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_dispatch_economics_breakdown(sweep_df: pd.DataFrame, out_path: Path) -> None:
    """Plot delivery latency (mean & P90) and trip/cost savings across fleet sizes."""
    imm = sweep_df[sweep_df["policy"] == "immediate"].sort_values("fleet_size")
    bat = sweep_df[sweep_df["policy"] == "smart_batch"].sort_values("fleet_size")
    fleets = imm["fleet_size"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.0), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel 1: Mean and P90 Delivery Time
    ax1.plot(
        fleets,
        imm["mean_delivery_min"],
        marker="o",
        linewidth=2.3,
        color="#DC2626",
        label="Immediate Mean ETA (min)",
    )
    ax1.plot(
        fleets,
        bat["mean_delivery_min"],
        marker="s",
        linewidth=2.3,
        color="#0D9488",
        label="Smart Batch Mean ETA (min)",
    )
    ax1.plot(
        fleets,
        imm["p90_delivery_min"],
        marker="o",
        linestyle="--",
        linewidth=1.8,
        color="#F87171",
        label="Immediate P90 ETA (min)",
    )
    ax1.plot(
        fleets,
        bat["p90_delivery_min"],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#2DD4BF",
        label="Smart Batch P90 ETA (min)",
    )
    ax1.axhline(15.0, color="#334155", linestyle=":", linewidth=1.4, label="15-Min SLA Threshold")

    ax1.set_title("Order-to-Door Latency vs Active Rider Fleet", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Active Rider Fleet Size", fontsize=10.0)
    ax1.set_ylabel("Delivery Time (minutes)", fontsize=10.0)
    ax1.set_xticks(fleets)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Panel 2: Cost per Order & Trip Reduction
    x = np.arange(len(fleets))
    width = 0.36
    bars1 = ax2.bar(
        x - width / 2,
        imm["rider_cost_per_order_inr"],
        width=width,
        color="#FCA5A5",
        edgecolor="#DC2626",
        label="Immediate Cost / Order (INR)",
    )
    bars2 = ax2.bar(
        x + width / 2,
        bat["rider_cost_per_order_inr"],
        width=width,
        color="#5EEAD4",
        edgecolor="#0D9488",
        label="Smart Batch Cost / Order (INR)",
    )

    for b in bars1:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 0.5,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#991B1B",
        )
    for b in bars2:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + 0.5,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#115E59",
        )

    ax2.set_title("Rider Cost per Order Across Fleet Sweep", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Active Rider Fleet Size", fontsize=10.0)
    ax2.set_ylabel("Rider Cost per Order (INR)", fontsize=10.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(f) for f in fleets])
    ax2.set_ylim(0, max(imm["rider_cost_per_order_inr"].max(), bat["rider_cost_per_order_inr"].max()) * 1.18)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True)

    fig.suptitle(
        "Discrete-Event Dispatch Performance: 12,000 Peak-Hour Bengaluru Orders",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
