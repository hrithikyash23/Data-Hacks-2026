from __future__ import annotations

import math

import pandas as pd

from scripts.build_targets import build_weekly_training_table
from scripts.engineer_stratification import build_weekly_stratification_table, week_start_utc


EPSILON = 0.01
VALIDATION_START = pd.Timestamp("2020-01-01", tz="UTC")
WINDOW_START = "2020-03-15"
WINDOW_END = "2020-06-01"
DECAY_CHECK_START = "2020-04-27"
DECAY_CHECK_END = "2020-06-01"

EXPECTED_LEADING_NANS = {
    "r_t": 1,
    "a_t": 2,
    "zscore_26w": 26,
}


def print_precomputation_audit(df: pd.DataFrame) -> None:
    """Print the epsilon-safety audit before engineering new features."""
    chl = df["Avg_Chloro"].dropna()
    leq_epsilon = int((chl <= EPSILON).sum())
    pct_leq_epsilon = leq_epsilon / len(chl)

    print("Pre-computation Audit:")
    print(f"min: {chl.min():.6f}")
    print(f"mean: {chl.mean():.6f}")
    print(f"max: {chl.max():.6f}")
    print(f"5th percentile: {chl.quantile(0.05):.6f}")
    print(f"rows where Avg_Chloro <= {EPSILON}: {leq_epsilon}")
    print("10 smallest non-null values:")
    print(chl.nsmallest(10).to_string(index=False))
    print()

    if pct_leq_epsilon > 0.05:
        raise RuntimeError(
            f"Epsilon distortion risk: {pct_leq_epsilon:.2%} of rows have Avg_Chloro <= {EPSILON}."
        )


def merge_physics(master_df: pd.DataFrame) -> pd.DataFrame:
    """Merge Stage 6A weekly Temp_Delta and Sal_Delta using the same Monday week key."""
    physics_weekly, _ = build_weekly_stratification_table()
    physics_weekly = physics_weekly.copy()
    physics_weekly["week_start"] = pd.to_datetime(physics_weekly["date"], utc=True)

    out = master_df.copy()
    before_rows = len(out)
    out["week_start"] = week_start_utc(out["time"])
    out = out.merge(
        physics_weekly[
            [
                "week_start",
                "Temp_Delta",
                "Sal_Delta",
                "SURF_TEMP_C",
                "BOT_TEMP_C",
                "SURF_SAL_PSU",
                "BOT_SAL_PSU",
            ]
        ],
        on="week_start",
        how="left",
    )

    print("Step 1: Merge Physics")
    print(f"Row count before merge: {before_rows}")
    print(f"Row count after merge: {len(out)}")
    print("NaN counts after merge:")
    print(out[["Temp_Delta", "Sal_Delta"]].isna().sum())
    print()

    return out


def add_transition_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the requested momentum-style transition features."""
    out = df.copy()
    c = out["Avg_Chloro"]

    out["r_t"] = ((c + EPSILON) / (c.shift(1) + EPSILON)).apply(math.log)
    out["a_t"] = c - 2 * c.shift(1) + c.shift(2)
    out["Momentum"] = c.ewm(span=3, adjust=False).mean() - c.ewm(
        span=13, adjust=False
    ).mean()

    causal_mean = c.shift(1).rolling(26, min_periods=26).mean()
    causal_std = c.shift(1).rolling(26, min_periods=26).std()
    out["zscore_26w"] = (c - causal_mean) / causal_std

    return out


def validate_unexpected_nans(df: pd.DataFrame) -> None:
    """Stop if differencing created NaNs beyond the expected leading rows."""
    train = df.loc[df["time"] < VALIDATION_START].copy().reset_index(drop=True)

    for col, expected in EXPECTED_LEADING_NANS.items():
        nan_mask = train[col].isna()
        unexpected_mask = nan_mask & (train.index >= expected)
        if unexpected_mask.any():
            unexpected_rows = train.loc[unexpected_mask, ["date"]]
            raise RuntimeError(
                f"Unexpected NaNs in {col}: count={len(unexpected_rows)}, "
                f"date_range={unexpected_rows['date'].min()} to {unexpected_rows['date'].max()}"
            )


def drop_optional_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Drop raw lag columns only if they exist."""
    out = df.copy()
    lag_cols = ["Avg_Chloro_lag1", "Avg_Chloro_lag2"]
    existing_lags = [col for col in lag_cols if col in out.columns]
    if existing_lags:
        out = out.drop(columns=existing_lags)
    return out


def clean_unavoidable_leading_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop only the unavoidable top rows with derivative/z-score NaNs."""
    required_cols = ["r_t", "a_t", "zscore_26w"]
    first_valid_idx = max(df[col].first_valid_index() for col in required_cols)
    dropped = int(first_valid_idx) if first_valid_idx is not None else 0
    return df.loc[first_valid_idx:].copy(), dropped


def candidate_feature_inventory(df: pd.DataFrame) -> list[str]:
    """Return candidate predictor columns only."""
    exclude = {
        "time",
        "date",
        "week_start",
        "Phase",
        "phase_3class",
        "target_tplus1",
        "Lingulodinium_polyedra",
        "SURF_TEMP_C",
        "BOT_TEMP_C",
        "SURF_SAL_PSU",
        "BOT_SAL_PSU",
    }
    return [col for col in df.columns if col not in exclude]


def print_audit(df: pd.DataFrame, dropped_rows: int) -> None:
    """Print the requested Stage 6B audit and stop."""
    feature_cols = candidate_feature_inventory(df)

    print("Feature Inventory:")
    print(feature_cols)
    print()

    print("Formula Verification:")
    print(
        "r_t = natural log of ((current week Avg_Chloro + 0.01) divided by "
        "(previous week Avg_Chloro + 0.01))."
    )
    print(
        "a_t = current week Avg_Chloro minus two times last week's Avg_Chloro "
        "plus the Avg_Chloro from two weeks ago."
    )
    print()

    print("Matrix Shape:")
    print(f"Rows dropped at top due to unavoidable derivative/z-score NaNs: {dropped_rows}")
    print(f"Final row count: {len(df)}")
    print(f"Final column count: {len(df.columns)}")
    print("NaN counts in engineered columns:")
    print(df[["r_t", "a_t", "Momentum", "zscore_26w"]].isna().sum())
    print()

    leq_epsilon = int((df["Avg_Chloro"] <= EPSILON).sum())
    pct_leq_epsilon = leq_epsilon / len(df)
    print("Epsilon Adequacy Check:")
    print(f"Rows where Avg_Chloro <= {EPSILON}: {leq_epsilon}")
    if pct_leq_epsilon > 0.05:
        print("Flag: distortion risk because more than 5 percent of rows are <= epsilon.")
    else:
        print("No epsilon distortion risk flagged.")
    print()

    print("Phase 3 Sign Check (critical):")
    decay_window = df.loc[
        (df["date"] >= DECAY_CHECK_START) & (df["date"] <= DECAY_CHECK_END),
        ["date", "r_t"],
    ]
    print(decay_window.to_string(index=False))
    if (decay_window["r_t"] < 0).any():
        print(
            "r_t does transition negative during the late-April to May 2020 decay window."
        )
    else:
        print(
            "Flag for supervisor review: r_t does not go negative in the late-April to May 2020 "
            "window. This may indicate a scientific or alignment issue."
        )
    print()

    print("2020 Critical Window:")
    window = df.loc[
        (df["date"] >= WINDOW_START) & (df["date"] <= WINDOW_END),
        ["date", "Avg_Chloro", "r_t", "a_t", "Momentum", "Temp_Delta", "target_tplus1"],
    ]
    print(window.to_string(index=False))


def main() -> None:
    master_df, _, _, _ = build_weekly_training_table()
    print_precomputation_audit(master_df)

    merged = merge_physics(master_df)
    engineered = add_transition_features(merged)
    validate_unexpected_nans(engineered)
    engineered = drop_optional_lags(engineered)
    final_df, dropped_rows = clean_unavoidable_leading_rows(engineered)
    print_audit(final_df, dropped_rows)


if __name__ == "__main__":
    main()
