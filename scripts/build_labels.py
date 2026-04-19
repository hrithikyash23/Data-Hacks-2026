from __future__ import annotations

import pandas as pd

from project_paths import HAB_CSV_PATH


DATA_PATH = (
    HAB_CSV_PATH
)

PHASE2_THRESHOLD = 100_000
ROLLING_WINDOW_WEEKS = 8
PRE_EVENT_WEEKS = 2
POST_EVENT_WEEKS = 2


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load the local Scripps HAB file and prepare weekly inputs."""
    df = pd.read_csv(csv_path, skiprows=[1])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    df["Avg_Chloro"] = df["Avg_Chloro"].ffill()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add baseline and slope features used by the heuristic label rules."""
    out = df.copy()
    out["chloro_roll_mean_8w"] = (
        out["Avg_Chloro"].rolling(window=ROLLING_WINDOW_WEEKS, min_periods=ROLLING_WINDOW_WEEKS).mean()
    )
    out["chloro_roll_std_8w"] = (
        out["Avg_Chloro"].rolling(window=ROLLING_WINDOW_WEEKS, min_periods=ROLLING_WINDOW_WEEKS).std()
    )
    out["chloro_slope_wow"] = out["Avg_Chloro"].diff()
    return out


def _phase2_event_bounds(phase2_mask: pd.Series) -> list[tuple[int, int]]:
    """Return inclusive start/end index pairs for contiguous Phase 2 runs."""
    event_bounds: list[tuple[int, int]] = []
    in_event = False
    start_idx = -1

    for idx, is_phase2 in phase2_mask.items():
        if is_phase2 and not in_event:
            start_idx = idx
            in_event = True
        elif not is_phase2 and in_event:
            event_bounds.append((start_idx, idx - 1))
            in_event = False

    if in_event:
        event_bounds.append((start_idx, int(phase2_mask.index[-1])))

    return event_bounds


def apply_labeling_logic(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the strict phase-order heuristic labeling rules."""
    labeled = df.copy()
    labeled["Phase"] = 0

    phase2_mask = labeled["Lingulodinium_polyedra"] > PHASE2_THRESHOLD
    labeled.loc[phase2_mask, "Phase"] = 2

    for start_idx, end_idx in _phase2_event_bounds(phase2_mask):
        pre_start = max(0, start_idx - PRE_EVENT_WEEKS)
        pre_end = start_idx
        post_start = end_idx + 1
        post_end = min(len(labeled), end_idx + 1 + POST_EVENT_WEEKS)

        pre_candidates = labeled.iloc[pre_start:pre_end]
        pre_mask = (
            (pre_candidates["Phase"] == 0)
            & (
                pre_candidates["Avg_Chloro"]
                > (
                    pre_candidates["chloro_roll_mean_8w"]
                    + pre_candidates["chloro_roll_std_8w"]
                )
            )
            & (pre_candidates["chloro_slope_wow"] > 0)
        )
        labeled.loc[pre_candidates.index[pre_mask], "Phase"] = 1

        post_candidates = labeled.iloc[post_start:post_end]
        post_mask = (
            (post_candidates["Phase"] == 0)
            & (post_candidates["chloro_slope_wow"] < 0)
        )
        labeled.loc[post_candidates.index[post_mask], "Phase"] = 3

    return labeled


def print_validation_output(df: pd.DataFrame) -> None:
    """Print class counts and exact Phase 2 dates for supervisor validation."""
    phase_counts = df["Phase"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
    print("Phase counts:")
    print(phase_counts)
    print()

    phase2_events = df.loc[
        df["Phase"] == 2,
        ["time", "Avg_Chloro", "Lingulodinium_polyedra"],
    ].copy()
    phase2_events["time"] = phase2_events["time"].dt.strftime("%Y-%m-%d")

    print("Phase 2 event weeks:")
    print(phase2_events.to_string(index=False))


def main() -> None:
    df = load_and_clean_data(DATA_PATH)
    df = engineer_features(df)
    df = apply_labeling_logic(df)
    print_validation_output(df)


if __name__ == "__main__":
    main()
