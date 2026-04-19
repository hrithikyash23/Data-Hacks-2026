from __future__ import annotations

import pandas as pd

from project_paths import SALT_CSV_PATH, TEMP_CSV_PATH


TEMP_PATH = TEMP_CSV_PATH
SALT_PATH = SALT_CSV_PATH
ALLOWED_FLAGS = {0, 5}
WINDOW_START = "2020-03-15"
WINDOW_END = "2020-05-15"


def find_header_row(csv_path: Path) -> int:
    """Return the 0-based row index where the real CSV header begins."""
    with csv_path.open("r", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle):
            if line.startswith("YEAR,MONTH,DAY,"):
                return idx
    raise ValueError(f"Could not find header row in {csv_path}")


def load_station_csv(csv_path: Path) -> pd.DataFrame:
    """Load a La Jolla shore-stations CSV starting at the true header row."""
    header_row = find_header_row(csv_path)
    return pd.read_csv(csv_path, skiprows=header_row)


def clean_temperature(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Keep only daily rows with valid surface/bottom temperature measurements."""
    before_count = len(df)
    out = df.copy()
    out["date"] = pd.to_datetime(out[["YEAR", "MONTH", "DAY"]], errors="coerce")
    out["SURF_FLAG"] = pd.to_numeric(out["SURF_FLAG"], errors="coerce")
    out["BOT_FLAG"] = pd.to_numeric(out["BOT_FLAG"], errors="coerce")
    out["SURF_TEMP_C"] = pd.to_numeric(out["SURF_TEMP_C"], errors="coerce")
    out["BOT_TEMP_C"] = pd.to_numeric(out["BOT_TEMP_C"], errors="coerce")

    out = out.loc[
        out["SURF_FLAG"].isin(ALLOWED_FLAGS)
        & out["BOT_FLAG"].isin(ALLOWED_FLAGS)
        & out["SURF_TEMP_C"].notna()
        & out["BOT_TEMP_C"].notna()
        & out["date"].notna()
    ].copy()

    out = out[["date", "SURF_TEMP_C", "BOT_TEMP_C", "SURF_FLAG", "BOT_FLAG"]]
    return out, before_count, len(out)


def clean_salinity(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Keep only daily rows with valid surface/bottom salinity measurements."""
    before_count = len(df)
    out = df.copy()
    out["date"] = pd.to_datetime(out[["YEAR", "MONTH", "DAY"]], errors="coerce")
    out["SURF_FLAG"] = pd.to_numeric(out["SURF_FLAG"], errors="coerce")
    out["BOT_FLAG"] = pd.to_numeric(out["BOT_FLAG"], errors="coerce")
    out["SURF_SAL_PSU"] = pd.to_numeric(out["SURF_SAL_PSU"], errors="coerce")
    out["BOT_SAL_PSU"] = pd.to_numeric(out["BOT_SAL_PSU"], errors="coerce")

    out = out.loc[
        out["SURF_FLAG"].isin(ALLOWED_FLAGS)
        & out["BOT_FLAG"].isin(ALLOWED_FLAGS)
        & out["SURF_SAL_PSU"].notna()
        & out["BOT_SAL_PSU"].notna()
        & out["date"].notna()
    ].copy()

    out = out[["date", "SURF_SAL_PSU", "BOT_SAL_PSU", "SURF_FLAG", "BOT_FLAG"]]
    return out, before_count, len(out)


def week_start_utc(series: pd.Series) -> pd.Series:
    """Return Monday week start timestamps aligned to the existing HAB workflow."""
    return series.dt.normalize() - pd.to_timedelta(series.dt.dayofweek, unit="D")


def build_weekly_stratification_table() -> tuple[pd.DataFrame, dict[str, int]]:
    """Load, clean, merge, and aggregate daily La Jolla physics into weekly means."""
    temp_raw = load_station_csv(TEMP_PATH)
    salt_raw = load_station_csv(SALT_PATH)

    temp_clean, temp_before, temp_after = clean_temperature(temp_raw)
    salt_clean, salt_before, salt_after = clean_salinity(salt_raw)

    daily = temp_clean.merge(salt_clean, on="date", how="inner", suffixes=("_temp", "_salt"))
    daily["Temp_Delta"] = daily["SURF_TEMP_C"] - daily["BOT_TEMP_C"]
    daily["Sal_Delta"] = daily["SURF_SAL_PSU"] - daily["BOT_SAL_PSU"]
    daily["week_start"] = week_start_utc(pd.to_datetime(daily["date"]))

    weekly = (
        daily.groupby("week_start", as_index=False)[
            [
                "SURF_TEMP_C",
                "BOT_TEMP_C",
                "Temp_Delta",
                "SURF_SAL_PSU",
                "BOT_SAL_PSU",
                "Sal_Delta",
            ]
        ]
        .mean()
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    weekly["date"] = weekly["week_start"].dt.strftime("%Y-%m-%d")

    counts = {
        "temp_before": temp_before,
        "temp_after": temp_after,
        "salt_before": salt_before,
        "salt_after": salt_after,
        "merged_daily": len(daily),
        "weekly_rows": len(weekly),
    }
    return weekly, counts


def print_audit(weekly: pd.DataFrame, counts: dict[str, int]) -> None:
    """Print the exact Stage 6A audit requested by the supervisor."""
    print("Row Counts:")
    print(f"Temperature daily rows before cleaning: {counts['temp_before']}")
    print(f"Temperature daily rows after cleaning: {counts['temp_after']}")
    print(f"Salinity daily rows before cleaning: {counts['salt_before']}")
    print(f"Salinity daily rows after cleaning: {counts['salt_after']}")
    print(f"Merged daily rows after alignment: {counts['merged_daily']}")
    print()

    print("Flag Policy:")
    print(f"Kept flag values: {sorted(ALLOWED_FLAGS)}")
    print()

    print("Weekly Shape:")
    print(counts["weekly_rows"])
    print()

    print("Date Range:")
    print(f"{weekly['date'].min()} to {weekly['date'].max()}")
    print()

    print("Missing Values:")
    print(weekly[["Temp_Delta", "Sal_Delta"]].isna().sum())
    print()

    print("Sanity Check (2020 Window):")
    window = weekly.loc[
        (weekly["date"] >= WINDOW_START) & (weekly["date"] <= WINDOW_END),
        [
            "date",
            "SURF_TEMP_C",
            "BOT_TEMP_C",
            "Temp_Delta",
            "SURF_SAL_PSU",
            "BOT_SAL_PSU",
            "Sal_Delta",
        ],
    ]
    print(window.to_string(index=False))


def main() -> None:
    weekly, counts = build_weekly_stratification_table()
    print_audit(weekly, counts)


if __name__ == "__main__":
    main()
