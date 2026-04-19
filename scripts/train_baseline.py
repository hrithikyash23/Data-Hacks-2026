from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from scripts.build_targets import build_weekly_training_table


FEATURE_COLUMNS = [
    "Avg_Chloro",
    "chloro_roll_mean_8w",
    "chloro_roll_std_8w",
    "chloro_slope_wow",
]
TARGET_COLUMN = "target_tplus1"
VALIDATION_START = pd.Timestamp("2020-01-01", tz="UTC")
RANDOM_STATE = 42


def build_train_validation_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the clean weekly table and split it chronologically."""
    df, _, _, _ = build_weekly_training_table()
    train_df = df.loc[df["time"] < VALIDATION_START].copy()
    val_df = df.loc[df["time"] >= VALIDATION_START].copy()

    if train_df.empty or val_df.empty:
        raise ValueError("Chronological split failed; train or validation set is empty.")

    return train_df, val_df


def build_feature_target_matrices(
    train_df: pd.DataFrame, val_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create anti-leakage feature matrices and targets."""
    x_train = train_df[FEATURE_COLUMNS].copy()
    x_val = val_df[FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].copy()
    y_val = val_df[TARGET_COLUMN].copy()
    return x_train, x_val, y_train, y_val


def train_baseline_model() -> tuple[
    RandomForestClassifier,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Train the approved baseline model and return split data for reuse."""
    train_df, val_df = build_train_validation_split()
    x_train, x_val, y_train, y_val = build_feature_target_matrices(train_df, val_df)

    model = RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(x_train, y_train)

    return model, train_df, val_df, x_train, x_val, y_train, y_val


def print_audit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_pred: pd.Series,
) -> None:
    """Print the exact audit requested for supervisor review."""
    print("Feature List:")
    print(FEATURE_COLUMNS)
    print()

    print("Date Ranges:")
    print(
        f"Train: {train_df['date'].min()} to {train_df['date'].max()}"
    )
    print(
        f"Validation: {val_df['date'].min()} to {val_df['date'].max()}"
    )
    print()

    print("Class Balance (Train):")
    print(y_train.value_counts().sort_index())
    print()

    print("Class Balance (Val):")
    print(y_val.value_counts().sort_index())
    print()

    print("Confusion Matrix:")
    labels = sorted(y_val.unique().tolist())
    print(confusion_matrix(y_val, y_pred, labels=labels))
    print()

    print("Classification Report:")
    print(
        classification_report(
            y_val,
            y_pred,
            labels=sorted(y_val.unique().tolist()),
            zero_division=0,
        )
    )


def main() -> None:
    model, train_df, val_df, _, x_val, y_train, y_val = train_baseline_model()
    y_pred = model.predict(x_val)

    print_audit(train_df, val_df, y_train, y_val, y_pred)


if __name__ == "__main__":
    main()
