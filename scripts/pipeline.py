"""
Phase 1: Data fetching (CalCOFI bottle / SIO Hydrographic via NOAA ERDDAP backup)
and mock HABMAP-style weekly phase labels for hackathon prototyping.

Not for production — HABMAP labels are mocked until real weekly pulls are wired.
"""

from __future__ import annotations

import io

import pandas as pd
import requests

ERDDAP_BASE = (
    "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/siocalcofiHydroBottle.csv"
)

# Window with known CalCOFI bottle coverage (adjust as needed).
ERDDAP_TIME_START = "2019-05-01T00:00:00Z"
ERDDAP_TIME_END = "2020-10-01T00:00:00Z"

ERDDAP_COLUMNS = (
    "time",
    "latitude",
    "longitude",
    "depthm",
    "t_degc",
    "salinity",
    "o2ml_l",
)


def build_erddap_url(
    columns: tuple[str, ...] = ERDDAP_COLUMNS,
    time_start: str = ERDDAP_TIME_START,
    time_end: str = ERDDAP_TIME_END,
) -> str:
    """Tabledap CSV URL with ISO-8601 bounds (required by this server)."""
    var_list = ",".join(columns)
    return (
        f"{ERDDAP_BASE}?"
        f"{var_list}"
        f"&time%3E={time_start}"
        f"&time%3C={time_end}"
    )


def fetch_calcofi_bottle_data(
    time_start: str = ERDDAP_TIME_START,
    time_end: str = ERDDAP_TIME_END,
    timeout: int = 300,
) -> pd.DataFrame:
    """Download CalCOFI SIO hydrographic bottle rows from the backup ERDDAP endpoint."""
    url = build_erddap_url(ERDDAP_COLUMNS, time_start, time_end)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    if response.text.lstrip().startswith("Error"):
        raise RuntimeError(f"ERDDAP error body:\n{response.text[:500]}")

    df = pd.read_csv(io.StringIO(response.text), skiprows=[1])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def mock_habmap_weekly_labels(week_starts: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Synthetic weekly HABMAP-style frame with phase_label (dev / hackathon only).

    Label rules (per project spec):
      * Normal = 0
      * Phase 2 = L. polyedra-style cell count > 100,000 / L (mock column)
      * Phase 1 = 1–2 calendar weeks before a Phase 2 week
      * Phase 3 = 1–3 weeks after Phase 2 where mock dissolved oxygen < 2 mg/L

    Priority if rules collide: Phase 2 > Phase 3 > Phase 1 > Normal.
    """
    weeks = week_starts.normalize().sort_values()
    n = len(weeks)
    if n == 0:
        return pd.DataFrame(
            columns=[
                "week_start",
                "mock_lp_polyedra_cells_per_l",
                "mock_dissolved_oxygen_mg_l",
                "phase_label",
            ]
        )

    # Baseline: oligotrophic-style counts and healthy oxygen.
    mock_lp = pd.Series(8_000 + (pd.RangeIndex(n) * 137) % 9_000, dtype="int64")
    mock_do = pd.Series(5.5 + (pd.RangeIndex(n) % 17) * 0.25, dtype="float64")

    # Inject one or two synthetic blooms in-window for non-trivial class balance.
    phase2_positions = sorted({n // 2, (n * 3) // 4})
    phase2_positions = [i for i in phase2_positions if 0 <= i < n]
    for i in phase2_positions:
        mock_lp.iloc[i] = 150_000

    # Post-bloom hypoxia windows: weeks +1..+3 after Phase 2 get DO < 2 mg/L when Phase 3 applies.
    for i in phase2_positions:
        for k in (1, 2, 3):
            j = i + k
            if j < n:
                mock_do.iloc[j] = 1.2 + 0.15 * (k - 1)

    labels = [0] * n

    for i in phase2_positions:
        for w in (i - 2, i - 1):
            if 0 <= w < n:
                labels[w] = 1

    for i in phase2_positions:
        for k in (1, 2, 3):
            w = i + k
            if w < n and float(mock_do.iloc[w]) < 2.0:
                labels[w] = 3

    for i in phase2_positions:
        labels[i] = 2

    return pd.DataFrame(
        {
            "week_start": weeks,
            "mock_lp_polyedra_cells_per_l": mock_lp.to_numpy(),
            "mock_dissolved_oxygen_mg_l": mock_do.to_numpy(),
            "phase_label": labels,
        }
    )


def week_period_monday_utc(series: pd.Series) -> pd.Series:
    """Pandas period 'W-MON' aligned to UTC week start (Monday)."""
    if getattr(series.dt, "tz", None) is not None:
        series = series.dt.tz_convert("UTC").dt.tz_localize(None)
    return series.dt.to_period("W-MON")


def merge_bottle_with_labels(
    bottle_df: pd.DataFrame, labels_df: pd.DataFrame
) -> pd.DataFrame:
    """Attach mock weekly phase_label to each bottle row via ISO week (Monday)."""
    out = bottle_df.copy()
    out["week_period"] = week_period_monday_utc(out["time"])
    lab = labels_df.copy()
    lab["week_period"] = week_period_monday_utc(
        pd.to_datetime(lab["week_start"], utc=True)
    )
    merge_cols = [
        "week_period",
        "phase_label",
        "mock_lp_polyedra_cells_per_l",
        "mock_dissolved_oxygen_mg_l",
    ]
    merged = out.merge(
        lab[merge_cols],
        on="week_period",
        how="left",
    )
    merged["phase_label"] = merged["phase_label"].fillna(0).astype(int)
    return merged


def main() -> None:
    bottle = fetch_calcofi_bottle_data()
    t_min = bottle["time"].min().normalize()
    t_max = bottle["time"].max().normalize()
    start_monday = t_min - pd.Timedelta(days=int(t_min.dayofweek))
    end_monday = t_max - pd.Timedelta(days=int(t_max.dayofweek))
    week_index = pd.date_range(
        start=start_monday, end=end_monday, freq="W-MON", tz="UTC"
    )
    labels = mock_habmap_weekly_labels(week_index)
    df = merge_bottle_with_labels(bottle, labels)

    print(df.head())
    print(df.shape)
    print(df["phase_label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
