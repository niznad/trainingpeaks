#!/usr/bin/env python3
"""
TrainingPeaks Workout Summary CSV Analyzer

Usage:
    python analyze.py workouts.csv
    python analyze.py workouts.csv --sport Bike
    python analyze.py workouts.csv --from 2024-01-01 --to 2024-12-31
    python analyze.py workouts.csv --no-plots
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec


# ---------------------------------------------------------------------------
# Column aliases — maps TrainingPeaks export names to internal names
# ---------------------------------------------------------------------------
COLUMN_MAP = {
    "date":         ["WorkoutDay", "Date", "date", "workout_day"],
    "title":        ["Title", "title", "WorkoutTitle"],
    "sport":        ["WorkoutType", "Sport", "sport", "Type", "type"],
    "duration_hrs": ["TimeTotalInHours", "DurationInHours", "Duration"],
    "distance_m":   ["DistanceInMeters", "Distance"],
    "tss":          ["TSS", "TSSActual", "tss", "TrainingStressScore"],
    "if_":          ["IF", "IFActual", "intensity_factor"],
    "avg_hr":       ["HeartRateAverage", "AvgHeartRateBPM", "AvgHR", "avg_heart_rate"],
    "max_hr":       ["HeartRateMax", "MaxHeartRateBPM", "MaxHR", "max_heart_rate"],
    "avg_power":    ["PowerAverage", "AvgPowerInWatts", "AvgPower", "avg_power"],
    "norm_power":   ["NormalizedPowerInWatts", "NP", "normalized_power"],
    "elevation_m":  ["ElevationGainInMeters", "ElevationGain", "elevation_gain"],
    "calories":     ["Energy", "CaloriesActual", "Calories", "calories"],
    "rpe":          ["Rpe", "RPE", "rpe"],
    "feeling":      ["Feeling", "feeling"],
    "cadence_avg":  ["CadenceAverage", "AvgCadence", "avg_cadence"],
    "velocity_avg": ["VelocityAverage", "AvgSpeed", "avg_speed"],
}

HR_ZONE_COLS  = [f"HRZone{i}Minutes"  for i in range(1, 11)]
PWR_ZONE_COLS = [f"PWRZone{i}Minutes" for i in range(1, 11)]


def find_column(df: pd.DataFrame, key: str) -> str | None:
    for candidate in COLUMN_MAP.get(key, []):
        if candidate in df.columns:
            return candidate
    return None


def load_csv(filepath: str) -> pd.DataFrame:
    path = Path(filepath)
    if not path.exists():
        sys.exit(f"File not found: {filepath}")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # --- date ---
    date_col = find_column(df, "date")
    if date_col is None:
        sys.exit(
            "Could not find a date column. Expected one of: "
            + ", ".join(COLUMN_MAP["date"])
        )
    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # --- sport ---
    sport_col = find_column(df, "sport")
    df["sport"] = df[sport_col].str.strip().fillna("Unknown") if sport_col else "Unknown"

    # --- numeric fields ---
    def _num(key: str, default=np.nan) -> pd.Series:
        col = find_column(df, key)
        if col:
            return pd.to_numeric(df[col], errors="coerce")
        return pd.Series(default, index=df.index)

    df["tss"]          = _num("tss",          0).fillna(0)
    df["duration_hrs"] = _num("duration_hrs", 0).fillna(0)
    df["distance_km"]  = _num("distance_m",   0).fillna(0) / 1000
    df["avg_hr"]       = _num("avg_hr")
    df["max_hr"]       = _num("max_hr")
    df["avg_power"]    = _num("avg_power")
    df["norm_power"]   = _num("norm_power")
    df["elevation_m"]  = _num("elevation_m")
    df["calories"]     = _num("calories")
    df["rpe"]          = _num("rpe")
    df["feeling"]      = _num("feeling")
    df["cadence_avg"]  = _num("cadence_avg")
    df["velocity_ms"]  = _num("velocity_avg")

    # velocity m/s → km/h
    df["speed_kmh"] = df["velocity_ms"] * 3.6

    # --- zone minutes ---
    for col in HR_ZONE_COLS + PWR_ZONE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            df[col] = 0.0

    # --- remove planned-only and Day Off rows ---
    # A row is "actual" if it has any duration or TSS recorded
    has_data = (df["duration_hrs"] > 0) | (df["tss"] > 0)
    is_day_off = df["sport"].str.lower() == "day off"
    df = df[has_data & ~is_day_off].reset_index(drop=True)

    return df


def filter_data(
    df: pd.DataFrame,
    sport: str | None,
    date_from: str | None,
    date_to: str | None,
) -> pd.DataFrame:
    if sport:
        df = df[df["sport"].str.lower() == sport.lower()]
    if date_from:
        df = df[df["date"] >= pd.to_datetime(date_from)]
    if date_to:
        df = df[df["date"] <= pd.to_datetime(date_to)]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# CTL / ATL / TSB
# ---------------------------------------------------------------------------
CTL_ALPHA = 1 - np.exp(-1 / 42)
ATL_ALPHA = 1 - np.exp(-1 / 7)


def calculate_training_load(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date", "tss", "ctl", "atl", "tsb"])

    daily = (
        df.groupby("date")["tss"]
        .sum()
        .reindex(
            pd.date_range(df["date"].min(), df["date"].max(), freq="D"),
            fill_value=0,
        )
        .reset_index()
    )
    daily.columns = ["date", "tss"]

    ctl, atl = 0.0, 0.0
    ctls, atls, tsbs = [], [], []
    for tss in daily["tss"]:
        ctl += CTL_ALPHA * (tss - ctl)
        atl += ATL_ALPHA * (tss - atl)
        ctls.append(ctl)
        atls.append(atl)
        tsbs.append(ctl - atl)

    daily["ctl"] = ctls
    daily["atl"] = atls
    daily["tsb"] = tsbs
    return daily


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame, load: pd.DataFrame) -> None:
    total = len(df)
    date_range = f"{df['date'].min().date()} → {df['date'].max().date()}"
    total_hours = df["duration_hrs"].sum()
    total_km    = df["distance_km"].sum()
    total_tss   = df["tss"].sum()
    avg_tss     = df[df["tss"] > 0]["tss"].mean()

    print("\n" + "=" * 56)
    print("  TrainingPeaks Workout Summary Analysis")
    print("=" * 56)
    print(f"  Period          : {date_range}")
    print(f"  Workouts        : {total}")
    print(f"  Total hours     : {total_hours:.1f} h")
    print(f"  Total distance  : {total_km:.0f} km  ({total_km * 0.621:.0f} mi)")
    print(f"  Total TSS       : {total_tss:.0f}")
    print(f"  Avg TSS/workout : {avg_tss:.1f}")

    avg_hr = df["avg_hr"].dropna()
    if not avg_hr.empty:
        print(f"  Avg heart rate  : {avg_hr.mean():.0f} bpm  (max {df['max_hr'].dropna().max():.0f} bpm)")

    avg_pwr = df["avg_power"].dropna()
    if not avg_pwr.empty:
        print(f"  Avg power       : {avg_pwr.mean():.0f} W")

    if not load.empty:
        last = load.iloc[-1]
        print(f"\n  Training load as of {load['date'].iloc[-1].date()}")
        print(f"    Fitness  (CTL) : {last['ctl']:.1f}")
        print(f"    Fatigue  (ATL) : {last['atl']:.1f}")
        print(f"    Form     (TSB) : {last['tsb']:.1f}")

    print("\n  Workouts by sport:")
    for sport, grp in df.groupby("sport"):
        pct = len(grp) / total * 100
        print(
            f"    {sport:<22} {len(grp):>3} workout(s)  "
            f"{grp['duration_hrs'].sum():>5.1f} h  "
            f"TSS {grp['tss'].sum():>6.0f}  ({pct:.0f}%)"
        )
    print("=" * 56 + "\n")

    # Per-workout detail
    print("  Workout detail:")
    cols_show = ["date", "sport", "duration_hrs", "distance_km", "avg_power", "avg_hr", "tss", "rpe"]
    detail = df[cols_show].copy()
    detail["date"]         = detail["date"].dt.strftime("%Y-%m-%d")
    detail["duration_hrs"] = detail["duration_hrs"].map("{:.2f}h".format)
    detail["distance_km"]  = detail["distance_km"].map(lambda x: f"{x:.1f}km" if x > 0 else "—")
    detail["avg_power"]    = detail["avg_power"].map(lambda x: f"{x:.0f}W" if pd.notna(x) and x > 0 else "—")
    detail["avg_hr"]       = detail["avg_hr"].map(lambda x: f"{x:.0f}bpm" if pd.notna(x) else "—")
    detail["tss"]          = detail["tss"].map(lambda x: f"{x:.0f}" if x > 0 else "—")
    detail["rpe"]          = detail["rpe"].map(lambda x: f"{x:.0f}/10" if pd.notna(x) else "—")
    detail.columns        = ["Date", "Sport", "Duration", "Distance", "AvgPower", "AvgHR", "TSS", "RPE"]
    print(detail.to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _has_zone_data(df: pd.DataFrame, cols: list[str]) -> bool:
    return df[cols].sum().sum() > 0


def plot_all(df: pd.DataFrame, load: pd.DataFrame) -> None:
    has_hr_zones  = _has_zone_data(df, HR_ZONE_COLS)
    has_pwr_zones = _has_zone_data(df, PWR_ZONE_COLS)
    n_zone_rows   = int(has_hr_zones) + int(has_pwr_zones)

    n_rows = 2 + (1 if n_zone_rows > 0 else 0)
    fig = plt.figure(figsize=(16, 5 * n_rows + 2))
    fig.suptitle("TrainingPeaks Analysis", fontsize=15, fontweight="bold", y=0.99)
    gs = GridSpec(n_rows, 2, figure=fig, hspace=0.5, wspace=0.35)

    # Row 0: Training Load (full width)
    ax_load = fig.add_subplot(gs[0, :])
    if not load.empty:
        ax_load.fill_between(load["date"], load["ctl"], alpha=0.2, color="#2196F3")
        ax_load.fill_between(load["date"], load["atl"], alpha=0.2, color="#F44336")
        ax_load.plot(load["date"], load["ctl"],  color="#2196F3", lw=2,   label="Fitness (CTL)")
        ax_load.plot(load["date"], load["atl"],  color="#F44336", lw=2,   label="Fatigue (ATL)")
        ax_load.plot(load["date"], load["tsb"],  color="#4CAF50", lw=1.5, ls="--", label="Form (TSB)")
        ax_load.axhline(0, color="gray", lw=0.7, ls=":")
        ax_load.set_title("Training Load — Fitness / Fatigue / Form")
        ax_load.set_ylabel("CTL / ATL / TSB")
        ax_load.legend(loc="upper left", fontsize=9)
        ax_load.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax_load.xaxis.set_major_locator(mdates.DayLocator())
        plt.setp(ax_load.get_xticklabels(), rotation=30, ha="right", fontsize=8)

    # Row 1 left: TSS per workout (bar by date)
    ax_tss = fig.add_subplot(gs[1, 0])
    df_tss = df[df["tss"] > 0].copy()
    dates_labels = df_tss["date"].dt.strftime("%a %m/%d")
    x = np.arange(len(df_tss))
    colors = ["#7986CB" if s == "Bike" else "#EF5350" if s == "Run"
              else "#66BB6A" if s == "Swim" else "#FFA726"
              for s in df_tss["sport"]]
    ax_tss.bar(x, df_tss["tss"], color=colors, edgecolor="none")
    ax_tss.set_xticks(x)
    ax_tss.set_xticklabels(dates_labels, rotation=30, ha="right", fontsize=8)
    ax_tss.set_title("TSS per Workout")
    ax_tss.set_ylabel("TSS")

    # Row 1 right: Sport breakdown pie
    ax_pie = fig.add_subplot(gs[1, 1])
    sport_counts = df["sport"].value_counts()
    ax_pie.pie(
        sport_counts.values,
        labels=sport_counts.index,
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 9},
    )
    ax_pie.set_title("Workout Count by Sport")

    # Row 2: Zone charts (if data present)
    if n_zone_rows > 0:
        zone_axes = []
        if has_hr_zones and has_pwr_zones:
            zone_axes = [fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])]
        elif has_hr_zones:
            zone_axes = [fig.add_subplot(gs[2, :])]
        else:
            zone_axes = [fig.add_subplot(gs[2, :])]

        if has_hr_zones:
            ax_hrz = zone_axes[0]
            hr_totals = df[HR_ZONE_COLS].sum()
            hr_labels = [f"Z{i}" for i in range(1, len(HR_ZONE_COLS) + 1)]
            hr_colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(hr_labels)))
            ax_hrz.bar(hr_labels, hr_totals.values, color=hr_colors, edgecolor="none")
            ax_hrz.set_title("Total HR Zone Minutes")
            ax_hrz.set_ylabel("Minutes")
            ax_hrz.set_xlabel("HR Zone")

        if has_pwr_zones:
            ax_pwrz = zone_axes[-1]
            pwr_totals = df[PWR_ZONE_COLS].sum()
            pwr_labels = [f"Z{i}" for i in range(1, len(PWR_ZONE_COLS) + 1)]
            pwr_colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(pwr_labels)))
            ax_pwrz.bar(pwr_labels, pwr_totals.values, color=pwr_colors, edgecolor="none")
            ax_pwrz.set_title("Total Power Zone Minutes")
            ax_pwrz.set_ylabel("Minutes")
            ax_pwrz.set_xlabel("Power Zone")

    plt.savefig("training_analysis.png", dpi=150, bbox_inches="tight")
    print("  Chart saved → training_analysis.png")
    plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a TrainingPeaks workout summary CSV export."
    )
    parser.add_argument("file", help="Path to the TrainingPeaks CSV file")
    parser.add_argument("--sport", help="Filter to a specific sport (e.g. Bike, Run)")
    parser.add_argument("--from", dest="date_from", metavar="YYYY-MM-DD")
    parser.add_argument("--to",   dest="date_to",   metavar="YYYY-MM-DD")
    parser.add_argument("--no-plots", action="store_true", help="Skip charts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df   = load_csv(args.file)
    df   = filter_data(df, args.sport, args.date_from, args.date_to)

    if df.empty:
        sys.exit("No workouts match the given filters.")

    load = calculate_training_load(df)
    print_summary(df, load)

    if not args.no_plots:
        plot_all(df, load)


if __name__ == "__main__":
    main()
