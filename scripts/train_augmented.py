from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from scripts.build_augmented_table import FEATURE_COLUMNS, build_augmented_training_table


TARGET_COLUMN = "target_tplus1"
VALIDATION_START = pd.Timestamp("2020-01-01", tz="UTC")
WINDOW_START = pd.Timestamp("2020-03-01", tz="UTC")
WINDOW_END = pd.Timestamp("2020-06-30 23:59:59", tz="UTC")
RANDOM_STATE = 42


def build_train_validation_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the augmented weekly table and split it chronologically."""
    df = build_augmented_training_table()
    train_df = df.loc[df["time"] < VALIDATION_START].copy()
    val_df = df.loc[df["time"] >= VALIDATION_START].copy()

    if train_df.empty or val_df.empty:
        raise ValueError("Chronological split failed; train or validation set is empty.")

    return train_df, val_df


def build_feature_target_matrices(
    train_df: pd.DataFrame, val_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create feature matrices and targets from the augmented table."""
    x_train = train_df[FEATURE_COLUMNS].copy()
    x_val = val_df[FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].copy()
    y_val = val_df[TARGET_COLUMN].copy()
    return x_train, x_val, y_train, y_val


def build_2020_window_table(
    model: RandomForestClassifier,
    val_df: pd.DataFrame,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> pd.DataFrame:
    """Return the March-June 2020 validation slice with predictions and probabilities."""
    window_mask = (val_df["time"] >= WINDOW_START) & (val_df["time"] <= WINDOW_END)
    window_df = val_df.loc[window_mask].copy()
    x_window = x_val.loc[window_df.index]
    y_window = y_val.loc[window_df.index]

    predicted_labels = model.predict(x_window)
    predicted_probabilities = model.predict_proba(x_window)
    class_to_position = {
        class_label: idx for idx, class_label in enumerate(model.classes_)
    }

    return pd.DataFrame(
        {
            "date": window_df["date"].to_numpy(),
            "True_Label": y_window.to_numpy(),
            "Predicted_Label": predicted_labels,
            "Prob_Normal": predicted_probabilities[:, class_to_position[0]],
            "Prob_Hazard": predicted_probabilities[:, class_to_position[1]],
            "Prob_Decay": predicted_probabilities[:, class_to_position[2]] if 2 in class_to_position else 0.0,
        }
    )


def print_audit(y_val: pd.Series, y_pred: pd.Series, window_table: pd.DataFrame) -> None:
    """Print the exact audit requested for supervisor review."""
    print("Classification Report:")
    print(
        classification_report(
            y_val,
            y_pred,
            labels=sorted(y_val.unique().tolist()),
            zero_division=0,
        )
    )
    print()

    print("Confusion Matrix:")
    labels = sorted(y_val.unique().tolist())
    print(confusion_matrix(y_val, y_pred, labels=labels))
    print()

    print("The 2020 Window Table:")
    print(window_table.to_string(index=False))


def main() -> None:
    train_df, val_df = build_train_validation_split()
    x_train, x_val, y_train, y_val = build_feature_target_matrices(train_df, val_df)

    model = RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_val)

    window_table = build_2020_window_table(model, val_df, x_val, y_val)
    print_audit(y_val, y_pred, window_table)


if __name__ == "__main__":
    main()
