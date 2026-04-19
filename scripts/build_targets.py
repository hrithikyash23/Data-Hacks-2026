from __future__ import annotations

import pandas as pd

from scripts.build_labels import (
    DATA_PATH,
    apply_labeling_logic,
    engineer_features,
    load_and_clean_data,
)


PHASE_TO_2CLASS = {
    0: 0,  # Normal
    1: 1,  # Anomaly (buildup)
    2: 1,  # Anomaly (active bloom)
    3: 1,  # Anomaly (decay)
}


def build_weekly_training_table() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Build the clean weekly training table for 1-week-ahead forecasting."""
    df = load_and_clean_data(DATA_PATH)
    df = engineer_features(df)
    df = apply_labeling_logic(df)

    pre_collapse_counts = df["Phase"].value_counts().reindex([0, 1, 2, 3], fill_value=0)

    df["phase_2class"] = df["Phase"].map(PHASE_TO_2CLASS).astype(int)
    df["phase_3class"] = df["phase_2class"]
    post_collapse_counts = df["phase_2class"].value_counts().reindex([0, 1], fill_value=0)

    df["target_tplus1"] = df["phase_2class"].shift(-1)
    target_counts = (
        df["target_tplus1"]
        .dropna()
        .astype(int)
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    df = df.dropna(subset=["target_tplus1"]).copy()
    df["target_tplus1"] = df["target_tplus1"].astype(int)
    df["date"] = df["time"].dt.strftime("%Y-%m-%d")

    return df, pre_collapse_counts, post_collapse_counts, target_counts


def print_audit(
    df: pd.DataFrame,
    pre_collapse_counts: pd.Series,
    post_collapse_counts: pd.Series,
    target_counts: pd.Series,
) -> None:
    """Print the exact audit output requested for supervisor review."""
    print(f"Data Shape: {df.shape}")
    print()

    print("Columns:")
    print(list(df.columns))
    print()

    print("Class Balance (Pre-Collapse):")
    print(pre_collapse_counts)
    print()

    print("Class Balance (Post-Collapse):")
    print(post_collapse_counts)
    print()

    print("Class Balance (Target):")
    print(target_counts)
    print()

    audit_cols = ["date", "Phase", "phase_2class", "target_tplus1"]

    print("Sanity Check (first 10 rows):")
    print(df[audit_cols].head(10).to_string(index=False))
    print()

    print("Sanity Check (last 5 rows):")
    print(df[audit_cols].tail(5).to_string(index=False))


def main() -> None:
    df, pre_collapse_counts, post_collapse_counts, target_counts = (
        build_weekly_training_table()
    )
    print_audit(df, pre_collapse_counts, post_collapse_counts, target_counts)


if __name__ == "__main__":
    main()
