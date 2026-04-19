from __future__ import annotations

import io

import pandas as pd
import requests

from scripts.build_targets import build_weekly_training_table


SCCOOS_BASE = (
    "https://erddap.sccoos.org/erddap/tabledap/HABs-ScrippsPier.csv"
)
SCCOOS_COLUMNS = [
    "time",
    "Temp",
    "Salinity",
]
SCCOOS_DATA_START = pd.Timestamp("2013-01-18T22:29:25Z")
ROLLING_BASELINE_WEEKS = 8

FEATURE_COLUMNS = [
    "Avg_Chloro",
    "chloro_roll_mean_8w",
    "chloro_roll_std_8w",
    "chloro_slope_wow",
    "Avg_Chloro_lag1",
    "Avg_Chloro_lag2",
    "Temp_Anomaly",
    "Salinity_Anomaly",
]


def week_start_utc(series: pd.Series) -> pd.Series:
    """Return Monday week start for a UTC datetime series."""
    return series.dt.normalize() - pd.to_timedelta(series.dt.dayofweek, unit="D")


def build_sccoos_url(time_start: pd.Timestamp, time_end: pd.Timestamp) -> str:
    var_list = ",".join(SCCOOS_COLUMNS)
    start_str = time_start.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_str = time_end.strftime("%Y-%m-%dT%H:%M:%SZ")
    return (
        f"{SCCOOS_BASE}?"
        f"{var_list}"
        f"&time%3E={start_str}"
        f"&time%3C={end_str}"
    )


def fetch_and_clean_sccoos(time_start: pd.Timestamp, time_end: pd.Timestamp) -> pd.DataFrame:
    """Fetch SCCOOS Scripps Pier weekly temperature/salinity direct equivalents."""
    frames: list[pd.DataFrame] = []
    chunk_start = time_start

    while chunk_start < time_end:
        chunk_end = min(chunk_start + pd.DateOffset(years=1), time_end)
        url = build_sccoos_url(chunk_start, chunk_end)
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        if response.text.lstrip().startswith("Error"):
            raise RuntimeError(f"SCCOOS ERDDAP error body:\n{response.text[:500]}")

        chunk_df = pd.read_csv(io.StringIO(response.text), skiprows=[1])
        chunk_df["time"] = pd.to_datetime(chunk_df["time"], utc=True)
        frames.append(chunk_df)
        chunk_start = chunk_end

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "Temp": "Temperature",
            "Salinity": "Salinity",
        }
    )
    df[["Temperature", "Salinity"]] = df[["Temperature", "Salinity"]].replace(-9999.0, pd.NA)
    df = df.dropna(subset=["Temperature"]).copy()
    return df


def build_weekly_sccoos_features(
    time_start: pd.Timestamp, time_end: pd.Timestamp
) -> pd.DataFrame:
    """Use weekly SCCOOS physics direct equivalents and compute past-only anomalies."""
    sccoos_df = fetch_and_clean_sccoos(time_start, time_end)
    sccoos_df["week_start"] = week_start_utc(sccoos_df["time"])

    weekly = (
        sccoos_df.groupby("week_start", as_index=False)[["Temperature", "Salinity"]]
        .mean()
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    weekly["Temp_Baseline_8w"] = (
        weekly["Temperature"].shift(1).rolling(ROLLING_BASELINE_WEEKS, min_periods=ROLLING_BASELINE_WEEKS).mean()
    )
    weekly["Temp_Anomaly"] = weekly["Temperature"] - weekly["Temp_Baseline_8w"]

    if weekly["Salinity"].notna().any():
        weekly["Salinity_Baseline_8w"] = (
            weekly["Salinity"].shift(1).rolling(ROLLING_BASELINE_WEEKS, min_periods=ROLLING_BASELINE_WEEKS).mean()
        )
        weekly["Salinity_Anomaly"] = weekly["Salinity"] - weekly["Salinity_Baseline_8w"]
    else:
        weekly["Salinity_Anomaly"] = 0.0

    return weekly[["week_start", "Temp_Anomaly", "Salinity_Anomaly"]].copy()


def build_augmented_training_table() -> pd.DataFrame:
    """Merge SCCOOS weekly context and explicit chlorophyll lags into the target table."""
    target_df, _, _, _ = build_weekly_training_table()
    target_df = target_df.copy()
    target_df["week_start"] = week_start_utc(target_df["time"])

    sccoos_time_start = max(target_df["time"].min(), SCCOOS_DATA_START)
    sccoos_time_end = target_df["time"].max() + pd.Timedelta(days=1)
    sccoos_weekly = build_weekly_sccoos_features(sccoos_time_start, sccoos_time_end)

    augmented = target_df.merge(sccoos_weekly, on="week_start", how="left")
    augmented = augmented.sort_values("time").reset_index(drop=True)

    augmented["Avg_Chloro_lag1"] = augmented["Avg_Chloro"].shift(1)
    augmented["Avg_Chloro_lag2"] = augmented["Avg_Chloro"].shift(2)

    augmented = augmented.dropna(subset=FEATURE_COLUMNS).copy()
    augmented["date"] = augmented["time"].dt.strftime("%Y-%m-%d")

    return augmented


def print_audit(df: pd.DataFrame) -> None:
    """Print the exact audit requested for supervisor review."""
    print(f"New Data Shape: {df.shape}")
    print()

    print("Augmented Feature List:")
    print(FEATURE_COLUMNS)
    print()

    print("NaN Check:")
    print(df[FEATURE_COLUMNS].isna().sum())
    print()

    window_start = "2020-03-15"
    window_end = "2020-05-01"
    audit_cols = [
        "date",
        "Avg_Chloro",
        "Avg_Chloro_lag1",
        "Temp_Anomaly",
        "Salinity_Anomaly",
    ]
    window_df = df.loc[(df["date"] >= window_start) & (df["date"] <= window_end), audit_cols]

    print("Sanity Check (2020 Window):")
    print(window_df.to_string(index=False))


def main() -> None:
    df = build_augmented_training_table()
    print_audit(df)


if __name__ == "__main__":
    main()
