from __future__ import annotations

import pandas as pd

from scripts.train_baseline import train_baseline_model


WINDOW_START = pd.Timestamp("2020-03-01", tz="UTC")
WINDOW_END = pd.Timestamp("2020-06-30 23:59:59", tz="UTC")


def build_2020_window_table() -> pd.DataFrame:
    """Return the March-June 2020 validation slice with predictions and probabilities."""
    model, _, val_df, _, x_val, _, y_val = train_baseline_model()

    window_mask = (val_df["time"] >= WINDOW_START) & (val_df["time"] <= WINDOW_END)
    window_df = val_df.loc[window_mask].copy()
    x_window = x_val.loc[window_df.index]
    y_window = y_val.loc[window_df.index]

    predicted_labels = model.predict(x_window)
    predicted_probabilities = model.predict_proba(x_window)
    class_to_position = {
        class_label: idx for idx, class_label in enumerate(model.classes_)
    }

    result = pd.DataFrame(
        {
            "date": window_df["date"].to_numpy(),
            "True_Label": y_window.to_numpy(),
            "Predicted_Label": predicted_labels,
            "Prob_Normal": predicted_probabilities[:, class_to_position[0]],
            "Prob_Hazard": predicted_probabilities[:, class_to_position[1]],
            "Prob_Decay": predicted_probabilities[:, class_to_position[2]] if 2 in class_to_position else 0.0,
        }
    )
    return result


def main() -> None:
    window_table = build_2020_window_table()
    print(window_table.to_string(index=False))


if __name__ == "__main__":
    main()
