from __future__ import annotations

import pickle
import shutil
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from inference import FEATURE_COLUMNS, VALIDATION_START, _fit_locked_model, _silent_stage6b_matrix
from project_paths import ROOT_DIR

THRESHOLD = 0.26
WINDOW_START = pd.Timestamp("2020-04-01", tz="UTC")
WINDOW_END = pd.Timestamp("2020-06-01 23:59:59", tz="UTC")
GATE_B_CUTOFF = pd.Timestamp("2020-04-20", tz="UTC")
ARTIFACT_DIR = ROOT_DIR
LIVE_ARTIFACT = ARTIFACT_DIR / "stage6e_model.pkl"
SENTINEL_ARTIFACT = ARTIFACT_DIR / "sentinel_model.pkl"
BACKUP_ARTIFACT = ARTIFACT_DIR / "sentinel_model_BACKUP_3class.pkl"


def _binary_target(series: pd.Series) -> pd.Series:
    return (series.astype(int) > 0).astype(int)


def _save_pickle(model: RandomForestClassifier, path: Path) -> None:
    with path.open("wb") as handle:
        pickle.dump(model, handle)


def _materialize_backup(train_df: pd.DataFrame) -> None:
    if BACKUP_ARTIFACT.exists():
        return
    if LIVE_ARTIFACT.exists():
        shutil.copy(LIVE_ARTIFACT, BACKUP_ARTIFACT)
        return

    baseline_model = _fit_locked_model(train_df)
    _save_pickle(baseline_model, BACKUP_ARTIFACT)


def main() -> None:
    start = time.perf_counter()

    matrix = _silent_stage6b_matrix()
    matrix = matrix.dropna(subset=FEATURE_COLUMNS + ["target_tplus1"]).copy()
    train_df = matrix.loc[matrix["date"] < VALIDATION_START].copy()
    val_df = matrix.loc[matrix["date"] >= VALIDATION_START].copy()

    _materialize_backup(train_df)

    x_train = train_df[FEATURE_COLUMNS].copy()
    x_val = val_df[FEATURE_COLUMNS].copy()
    y_train = _binary_target(train_df["target_tplus1"])
    y_val = _binary_target(val_df["target_tplus1"])

    model = RandomForestClassifier(class_weight="balanced", random_state=42)
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_val)
    class_to_idx = {label: idx for idx, label in enumerate(model.classes_)}
    prob_anomaly = probabilities[:, class_to_idx[1]]
    prob_normal = probabilities[:, class_to_idx[0]]
    predicted_anomaly = (prob_anomaly >= THRESHOLD).astype(int)

    val_scored = val_df.loc[:, ["date"]].copy()
    val_scored["True_Label_Anomaly"] = y_val.to_numpy()
    val_scored["Prob_Normal"] = prob_normal
    val_scored["Prob_Anomaly"] = prob_anomaly
    val_scored["Predicted_Label_Anomaly"] = predicted_anomaly

    mean_prob_anomaly = float(val_scored.loc[val_scored["True_Label_Anomaly"] == 1, "Prob_Anomaly"].mean())
    mean_prob_normal = float(val_scored.loc[val_scored["True_Label_Anomaly"] == 0, "Prob_Anomaly"].mean())
    separation_ratio = mean_prob_anomaly / mean_prob_normal if mean_prob_normal else float("inf")

    recall = float(
        (
            (val_scored["Predicted_Label_Anomaly"] == 1)
            & (val_scored["True_Label_Anomaly"] == 1)
        ).sum()
        / max(1, (val_scored["True_Label_Anomaly"] == 1).sum())
    )
    false_positive_rate = float(
        (
            (val_scored["Predicted_Label_Anomaly"] == 1)
            & (val_scored["True_Label_Anomaly"] == 0)
        ).sum()
        / max(1, (val_scored["True_Label_Anomaly"] == 0).sum())
    )

    window = val_scored.loc[
        (val_scored["date"] >= WINDOW_START) & (val_scored["date"] <= WINDOW_END),
        ["date", "Prob_Anomaly", "Predicted_Label_Anomaly"],
    ].copy()
    first_flag = window.loc[window["Predicted_Label_Anomaly"] == 1, "date"].min()

    gate_a = recall > 0.30
    gate_b = pd.notna(first_flag) and first_flag <= GATE_B_CUTOFF
    gate_c = false_positive_rate < 0.15

    if gate_a and gate_b and gate_c:
        _save_pickle(model, LIVE_ARTIFACT)
        _save_pickle(model, SENTINEL_ARTIFACT)
        final_decision = "SHIP"
    else:
        if BACKUP_ARTIFACT.exists():
            if LIVE_ARTIFACT.exists():
                shutil.copy(BACKUP_ARTIFACT, LIVE_ARTIFACT)
            if SENTINEL_ARTIFACT.exists():
                shutil.copy(BACKUP_ARTIFACT, SENTINEL_ARTIFACT)
        final_decision = "REVERT"

    elapsed_minutes = (time.perf_counter() - start) / 60.0

    print("Validation Summary")
    print(f"Mean Prob_Anomaly | true anomaly weeks | {mean_prob_anomaly:.4f}")
    print(f"Mean Prob_Anomaly | true normal weeks  | {mean_prob_normal:.4f}")
    print(f"Separation Ratio  | anomaly/normal     | {separation_ratio:.4f}")
    print()
    print("2020 Window Predictions")
    window_out = window.copy()
    window_out["date"] = window_out["date"].dt.strftime("%Y-%m-%d")
    print(window_out.to_string(index=False))
    print()
    print("Gate | Status | Value | Rule")
    print(f"A | {'PASS' if gate_a else 'FAIL'} | recall={recall:.4f} | recall > 0.30")
    print(
        "B | "
        f"{'PASS' if gate_b else 'FAIL'} | "
        f"first_flag={(first_flag.strftime('%Y-%m-%d') if pd.notna(first_flag) else 'NONE')} | "
        "first flag <= 2020-04-20"
    )
    print(f"C | {'PASS' if gate_c else 'FAIL'} | false_positive_rate={false_positive_rate:.4f} | false positive rate < 0.15")
    print()
    print(f"Final Decision | {final_decision}")
    print(f"Elapsed Time (minutes) | {elapsed_minutes:.2f}")


if __name__ == "__main__":
    main()
