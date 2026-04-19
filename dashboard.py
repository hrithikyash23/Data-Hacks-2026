from __future__ import annotations

import io
import os
import time
from datetime import datetime, timedelta, timezone

import cv2
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import streamlit.components.v1 as components

import inference
import serial_bridge
from camera_bridge import get_camera_classification


st.set_page_config(
    page_title="La Jolla Red Tide Sentinel",
    layout="wide",
    page_icon="🌊"
)

st.markdown("""
<style>
.main { background-color: #0A1628; }
.block-container { padding-top: 1rem; }
.stAlert { border-radius: 8px; }

.phase-card {
    border-radius: 16px;
    padding: 40px 30px;
    text-align: center;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}

.phase-name {
    font-size: 72px;
    font-weight: 900;
    color: white;
    line-height: 1.0;
    margin-bottom: 16px;
    letter-spacing: -2px;
}

.phase-subtitle {
    font-size: 18px;
    color: rgba(255,255,255,0.85);
    margin-bottom: 20px;
    max-width: 300px;
    line-height: 1.4;
}

.phase-badge {
    font-size: 13px;
    color: rgba(255,255,255,0.6);
    font-family: monospace;
    margin-top: 20px;
}

.stat-card {
    background: #1E3A5F;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
    border: 1px solid #2E5A8E;
}

.stat-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #7BA3C8;
    margin-bottom: 8px;
}

.stat-value {
    font-size: 28px;
    font-weight: 700;
    color: white;
}

.stat-unit {
    font-size: 14px;
    color: #7BA3C8;
    margin-left: 4px;
}

.section-header {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #7BA3C8;
    margin-bottom: 4px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: white;
    margin-bottom: 4px;
}

.section-desc {
    font-size: 13px;
    color: #7BA3C8;
    margin-bottom: 20px;
}

.story-banner {
    background: #1E3A5F;
    border-left: 4px solid #2E86C1;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 20px;
}

.replay-card {
    background: #1E3A5F;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
    border: 1px solid #2E5A8E;
}

.replay-prob {
    font-size: 48px;
    font-weight: 900;
    color: white;
}

.event-annotation {
    background: rgba(192,57,43,0.2);
    border: 1px solid #C0392B;
    border-radius: 8px;
    padding: 12px 16px;
    margin-top: 12px;
    font-size: 13px;
    color: #E88;
}
</style>
""", unsafe_allow_html=True)

ANOMALY_THRESHOLD = 0.26
SCCOOS_URL = (
    "https://erddap.sccoos.org/erddap/tabledap/autoss.csv"
    "?time,temperature,chlorophyll,salinity"
    "&station=%22scripps_pier%22"
    "&time>=now-210days"
)

replay_2020 = {
    "2020-04-07": {"prob": 0.00, "phase": "NORMAL", "color": "#2E86C1", "label": "Normal conditions"},
    "2020-04-13": {"prob": 0.02, "phase": "NORMAL", "color": "#2E86C1", "label": "Normal conditions"},
    "2020-04-20": {"prob": 0.61, "phase": "ANOMALY", "color": "#E67E22", "label": "First alarm fires"},
    "2020-04-27": {"prob": 0.70, "phase": "ANOMALY", "color": "#E67E22", "label": "Bloom accelerating"},
    "2020-05-04": {"prob": 0.95, "phase": "ANOMALY", "color": "#C0392B", "label": "PEAK · 29.3M cells/L"},
    "2020-05-11": {"prob": 0.92, "phase": "ANOMALY", "color": "#C0392B", "label": "Decay beginning"},
    "2020-05-18": {"prob": 0.48, "phase": "WATCH", "color": "#E67E22", "label": "Hypoxia risk"},
    "2020-05-26": {"prob": 0.17, "phase": "NORMAL", "color": "#2E86C1", "label": "Conditions clearing"},
    "2020-06-01": {"prob": 0.19, "phase": "NORMAL", "color": "#2E86C1", "label": "Normal restored"}
}


def default_serial_port() -> str:
    if os.name == "nt":
        return "COM3"
    if os.name == "posix":
        return "/dev/ttyUSB0"
    return ""


def build_placeholder_macro() -> pd.DataFrame:
    end_time = datetime.now(timezone.utc)
    rows = []
    for days_ago in range(29, -1, -1):
        ts = end_time - timedelta(days=days_ago)
        rows.append(
            {
                "time": ts,
                "temperature": 17.0 + (days_ago % 5) * 0.15,
                "chlorophyll": 2.5 + (days_ago % 4) * 0.2,
                "salinity": 33.4 + (days_ago % 3) * 0.03,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(ttl=240, show_spinner=False)
def fetch_live_macro_data() -> pd.DataFrame:
    response = requests.get(SCCOOS_URL, timeout=20)
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text), skiprows=[1])
    frame.columns = [column.strip().lower() for column in frame.columns]
    rename_map = {
        "temp": "temperature",
        "chlorophyll ug/l": "chlorophyll",
    }
    frame = frame.rename(columns=rename_map)

    required = {"time", "temperature", "chlorophyll"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing live feed columns: {sorted(missing)}")

    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    for column in ["temperature", "chlorophyll", "salinity"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            frame[column] = pd.NA
    frame = frame.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    if frame.empty:
        raise ValueError("Live feed returned no usable rows.")
    return frame


def render_stat_card(label: str, value: str, note: str, small_text: str | None = None) -> None:
    extra = f"<div style='font-size:12px; color:#7BA3C8; margin-top:8px;'>{small_text}</div>" if small_text else ""
    st.markdown(
        f"""
        <div class='stat-card'>
          <div class='stat-label'>{label}</div>
          <div class='stat-value'>{value}</div>
          <div style='font-size:13px; color:#7BA3C8; margin-top:8px;'>{note}</div>
          {extra}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_cells_per_l(cells: float) -> str:
    if cells >= 1_000_000:
        return f"{cells / 1_000_000:.1f}M cells/L"
    if cells >= 1_000:
        return f"{cells:,.0f} cells/L"
    if cells <= 0:
        return "not detected"
    return f"{cells:.0f} cells/L"


def _describe_observed_state(phase: int, cells: float) -> tuple[str, str]:
    cells_text = _format_cells_per_l(cells)
    if phase == 2:
        return "Active bloom underway", f"L. polyedra measured at {cells_text}."
    if phase == 1:
        return "Bloom buildup underway", f"Pre-bloom anomaly week · {cells_text}."
    if phase == 3:
        return "Decay / hypoxia risk", f"Post-bloom stress week · {cells_text}."
    if cells <= 0:
        return "No bloom detected", "L. polyedra not detected in the sample."
    return "Background conditions", f"L. polyedra measured at {cells_text}."


def _describe_model_output(prob_hazard: float) -> tuple[str, str, str]:
    if prob_hazard >= 0.80:
        return "#C0392B", "HIGH RISK", "Strong anomaly signal for the next 7 days"
    if prob_hazard >= ANOMALY_THRESHOLD:
        return "#E67E22", "ANOMALY", "Alarm fires for the next 7 days"
    if prob_hazard >= 0.15:
        return "#F39C12", "WATCH", "Elevated but sub-threshold anomaly signal"
    return "#2E86C1", "NORMAL", "Model stays quiet for the next 7 days"


@st.cache_data(ttl=3600, show_spinner=False)
def build_historical_replay() -> pd.DataFrame:
    bundle = inference.load_demo_bundle()
    model = bundle["model"]
    matrix = bundle["matrix"].copy()
    replay_df = matrix.loc[
        (matrix["date"] >= pd.Timestamp("2010-01-01", tz="UTC"))
        & (matrix["date"] < pd.Timestamp("2021-01-01", tz="UTC"))
    ].copy()

    probabilities = model.predict_proba(replay_df[inference.FEATURE_COLUMNS])
    class_to_idx = {label: idx for idx, label in enumerate(model.classes_)}
    replay_df["Prob_Hazard"] = probabilities[:, class_to_idx[1]]
    replay_df["year"] = replay_df["date"].dt.year
    replay_df["date_label"] = replay_df["date"].dt.strftime("%Y-%m-%d")

    observed = replay_df.apply(
        lambda row: _describe_observed_state(
            int(row["Phase"]),
            float(pd.to_numeric(row["Lingulodinium_polyedra"], errors="coerce") or 0.0),
        ),
        axis=1,
    )
    predicted = replay_df["Prob_Hazard"].apply(_describe_model_output)

    replay_df["observed_title"] = observed.map(lambda item: item[0])
    replay_df["observed_detail"] = observed.map(lambda item: item[1])
    replay_df["model_color"] = predicted.map(lambda item: item[0])
    replay_df["model_phase"] = predicted.map(lambda item: item[1])
    replay_df["model_detail"] = predicted.map(lambda item: item[2])
    replay_df["event_note"] = replay_df.apply(
        lambda row: (
            "Observed bloom week at Scripps Pier. Compare the measured ocean state on the left "
            "with the model's next-week anomaly probability on the right."
            if int(row["Phase"]) in {1, 2, 3}
            else ""
        ),
        axis=1,
    )
    return replay_df


def capture_camera_state() -> dict[str, object]:
    try:
        camera_label, red_ratio, frame = get_camera_classification(camera_index=None)
    except Exception:
        camera_label, red_ratio, frame = "OFFLINE", 0.0, None

    connected = camera_label != "OFFLINE" and frame is not None
    st.session_state["camera_connected"] = connected
    st.session_state["camera_red_ratio"] = red_ratio if connected else None
    return {
        "label": camera_label,
        "red_ratio": float(red_ratio),
        "frame": frame,
        "connected": connected,
    }


def resolve_display_phase(prob_anomaly: float | None, camera_state: dict[str, object]) -> tuple[str, str, str, str]:
    if prob_anomaly is None or prob_anomaly < ANOMALY_THRESHOLD:
        return (
            "NORMAL",
            "#2E86C1",
            "Ocean conditions stable. Physics show no bloom momentum.",
            "✓ Safe to dive at La Jolla Cove",
        )
    if not camera_state["connected"]:
        return (
            "ANOMALY DETECTED",
            "#C0392B",
            "Physical anomaly detected. Camera offline.",
            "⚠ Caution · Visual classification unavailable",
        )
    if camera_state["label"] == "ACTIVE BLOOM":
        return (
            "ACTIVE BLOOM",
            "#E67E22",
            "Living bloom detected. Peridinin pigment confirmed by camera.",
            "⚠ Zero visibility · Bioluminescence tonight",
        )
    if camera_state["label"] == "NORMAL":
        return (
            "NORMAL",
            "#2E86C1",
            "Live camera feed shows normal water conditions at the cove edge.",
            "✓ Visual feed currently looks clear",
        )
    return (
        "ANOMALY DETECTED",
        "#C0392B",
        "Physical anomaly detected, but the visual classifier did not confirm an active bloom.",
        "⚠ Review live feed and edge-node readings",
    )


with st.sidebar:
    st.header("Demo Controls")
    port = st.text_input("Arduino USB port", value=default_serial_port())
    baud = st.number_input("Baud", value=9600, min_value=300, step=300)
    if st.button("Refresh macro feed now", use_container_width=True):
        fetch_live_macro_data.clear()
    if st.button("Reconnect Arduino bridge", use_container_width=True, type="primary"):
        serial_bridge.start_serial_bridge(port=port, baud=int(baud))
    st.caption("The dashboard never opens the serial port directly; it only uses the shared bridge module.")

if port:
    serial_bridge.start_serial_bridge(port=port, baud=int(baud))

macro_df = None
macro_status = "placeholder"
macro_source = "safe placeholder"
try:
    macro_df = fetch_live_macro_data()
    st.session_state["last_good_macro_df"] = macro_df.copy()
    macro_status = "live"
    macro_source = "SCCOOS ERDDAP"
except Exception:
    cached_df = st.session_state.get("last_good_macro_df")
    if cached_df is not None and not cached_df.empty:
        macro_df = cached_df.copy()
        macro_status = "cached"
        macro_source = "session cache"
    else:
        macro_df = build_placeholder_macro()

camera_state = capture_camera_state()
prediction_result = None
live_features = None
prob_anomaly = None

try:
    live_features, _ = inference.build_live_features(
        macro_df=macro_df,
        arduino_state=serial_bridge.ARDUINO_STATE,
    )
    prediction_result = inference.predict_phase(live_features)
    prob_anomaly = float(prediction_result["Prob_Hazard"])
except Exception as exc:
    st.error(f"Live inference unavailable: {exc}")

display_phase, display_color, display_text, display_action = resolve_display_phase(prob_anomaly, camera_state)
arduino_phase = 0 if display_phase == "NORMAL" else 1 if display_phase == "ACTIVE BLOOM" else 2
serial_bridge.send_phase(arduino_phase)

feed_status = "Live" if macro_status == "live" else "Cached" if macro_status == "cached" else "Offline"
arduino_status = "Connected" if serial_bridge.ARDUINO_STATE.get("connected") else "Disconnected"
camera_status = "Active" if camera_state["connected"] else "Sleep"

st.info(
    f"🌊 Scripps Pier: {feed_status}  |  📡 Edge Node: {arduino_status}  |  📷 Camera: {camera_status}"
)

st.markdown("""
<div style='padding: 20px 0 10px 0;'>
<div style='font-size:11px; text-transform:uppercase;
letter-spacing:3px; color:#7BA3C8;'>
LA JOLLA COVE · SAN DIEGO · POWERED BY 18YR SCRIPPS RECORD
</div>
<div style='font-size:36px; font-weight:900; color:white;
margin:8px 0;'>
Red Tide Sentinel
</div>
<div style='font-size:14px; color:#7BA3C8;'>
The last 800 meters between Scripps Pier and the diver.
</div>
</div>
""", unsafe_allow_html=True)

latest_macro = macro_df.iloc[-1]
turbidity_value = serial_bridge.ARDUINO_STATE.get("turbidity")
cup_temperature_value = serial_bridge.ARDUINO_STATE.get("temperature")
thermal_delta_value = None
if live_features is not None and "Temp_Delta" in live_features:
    thermal_delta_value = float(live_features["Temp_Delta"])

turbidity_display = "Connecting..." if turbidity_value is None else f"{float(turbidity_value):.0f}"
turbidity_note = "(higher transmission = clearer water)"
if turbidity_value is not None and float(turbidity_value) < 400:
    turbidity_note = "(particles detected)"

thermal_display = "Connecting..." if thermal_delta_value is None else f"{thermal_delta_value:+.2f} <span class='stat-unit'>C</span>"
cup_temperature_display = "Connecting..." if cup_temperature_value is None else f"{float(cup_temperature_value):.2f} <span class='stat-unit'>C</span>"
cup_temperature_context = None if thermal_delta_value is None else f"regional stratification: {thermal_delta_value:+.2f} C"
chlorophyll_value = pd.to_numeric(latest_macro["chlorophyll"], errors="coerce")
chlorophyll_display = "Connecting..." if pd.isna(chlorophyll_value) else f"{float(chlorophyll_value):.2f} <span class='stat-unit'>mg/m3</span>"
camera_label = str(camera_state["label"])
camera_ratio_text = f"red_ratio: {float(camera_state['red_ratio']):.4f}" if camera_state["connected"] else None

left_col, right_col = st.columns([1, 1])

with left_col:
    st.markdown("""
    <div class='section-header'>Edge Node · Live Observation</div>
    <div class='section-title'>Current Conditions</div>
    <div class='section-desc'>
    What the hardware is measuring right now at the cove edge.
    </div>
    """, unsafe_allow_html=True)

    render_stat_card("OPTICAL TURBIDITY", turbidity_display, turbidity_note)
    render_stat_card(
        "LOCAL CUP TEMPERATURE",
        cup_temperature_display,
        "thermistor in demo cup at the cove edge",
        small_text=cup_temperature_context,
    )
    render_stat_card(
        "REGIONAL CHLOROPHYLL",
        chlorophyll_display,
        "from Scripps Pier live feed",
    )
    render_stat_card(
        "CAMERA CLASSIFICATION",
        camera_label,
        "RGB visual condition classifier",
        small_text=camera_ratio_text,
    )

    if camera_state["frame"] is not None:
        st.image(
            cv2.cvtColor(camera_state["frame"], cv2.COLOR_BGR2RGB),
            caption="Live camera feed · visual condition classifier",
            use_container_width=True,
        )
    else:
        st.markdown("""
        <div class='stat-card' style='text-align:center;
        padding:40px; color:#7BA3C8;'>
        📷 Camera node · Wiring in progress<br>
        <small>Will show live bloom/decay classification</small>
        </div>
        """, unsafe_allow_html=True)

with right_col:
    st.markdown("""
    <div class='section-header'>Sentinel AI · Binary Anomaly Model</div>
    <div class='section-title'>7-Day Forecast</div>
    <div class='section-desc'>
    18 years of Scripps Pier bloom data. 5.1x signal separation.
    Stage 6E binary threshold 0.26.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class='phase-card' style='background:{display_color};'>
      <div style='font-size:11px; text-transform:uppercase;
      letter-spacing:3px; color:rgba(255,255,255,0.7);
      margin-bottom:16px;'>
      PREDICTED WATER QUALITY · NEXT 7 DAYS
      </div>
      <div class='phase-name'>{display_phase}</div>
      <div class='phase-subtitle'>{display_text}</div>
      <div style='font-size:20px; color:white;
      font-weight:700; margin:16px 0;'>
      {display_action}
      </div>
      <div class='phase-badge'>
      5.1x signal separation · 18yr Scripps Pier record ·
      threshold 0.26
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style='padding:16px 0 8px 0;'>
<div style='font-size:10px; text-transform:uppercase;
letter-spacing:2.5px; color:#7BA3C8;'>
SENTINEL AI · MODEL CARD
</div>
<div style='font-size:20px; font-weight:700;
color:white; margin:4px 0;'>
Binary Anomaly Detector for L. polyedra
</div>
<div style='font-size:12px; color:#7BA3C8;'>
Class-balanced Random Forest · Trained 2008-2019 ·
Validated on 2020-2025 held-out data · Threshold 0.26
</div>
</div>
""", unsafe_allow_html=True)

model_col1, model_col2, model_col3, model_col4 = st.columns(4)

with model_col1:
    st.markdown("""
    <div style='background:#1E3A5F; border-radius:12px;
    padding:20px; border:1px solid #2E5A8E; height:190px;'>
    <div style='font-size:10px; text-transform:uppercase;
    letter-spacing:1.5px; color:#7BA3C8; margin-bottom:8px;'>
    SIGNAL SEPARATION
    </div>
    <div style='font-size:42px; font-weight:900; color:#2ECC71;'>
    5.1x
    </div>
    <div style='font-size:12px; color:#7BA3C8; margin-top:8px; line-height:1.5;'>
    Mean anomaly probability during true bloom weeks vs
    true normal weeks. Validated on 2020-2025 held-out data.
    </div>
    </div>
    """, unsafe_allow_html=True)

with model_col2:
    st.markdown("""
    <div style='background:#1E3A5F; border-radius:12px;
    padding:20px; border:1px solid #2E5A8E; height:190px;'>
    <div style='font-size:10px; text-transform:uppercase;
    letter-spacing:1.5px; color:#7BA3C8; margin-bottom:8px;'>
    BLOOM WEEK RECALL
    </div>
    <div style='font-size:42px; font-weight:900; color:#F39C12;'>
    32%
    </div>
    <div style='font-size:12px; color:#7BA3C8; margin-top:8px; line-height:1.5;'>
    Fraction of true anomaly weeks detected at threshold 0.26.
    Limited by surface-only sensing.
    </div>
    </div>
    """, unsafe_allow_html=True)

with model_col3:
    st.markdown("""
    <div style='background:#1E3A5F; border-radius:12px;
    padding:20px; border:1px solid #2E5A8E; height:190px;'>
    <div style='font-size:10px; text-transform:uppercase;
    letter-spacing:1.5px; color:#7BA3C8; margin-bottom:8px;'>
    NORMAL WEEKS MISFLAGGED
    </div>
    <div style='font-size:42px; font-weight:900; color:#2ECC71;'>
    5.6%
    </div>
    <div style='font-size:12px; color:#7BA3C8; margin-top:8px; line-height:1.5;'>
    Fraction of true normal weeks incorrectly flagged
    </div>
    </div>
    """, unsafe_allow_html=True)

with model_col4:
    st.markdown("""
    <div style='background:#1E3A5F; border-radius:12px;
    padding:20px; border:1px solid #2E5A8E; height:190px;'>
    <div style='font-size:10px; text-transform:uppercase;
    letter-spacing:1.5px; color:#7BA3C8; margin-bottom:8px;'>
    SCRIPPS PIER RECORD
    </div>
    <div style='font-size:42px; font-weight:900;
    color:#2E86C1;'>
    18yr
    </div>
    <div style='font-size:12px; color:#7BA3C8; margin-top:8px; line-height:1.5;'>
    2008-2019 HABMAP weekly L. polyedra cell counts.
    Species-specific, not general water quality.
    </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

feat_col1, feat_col2 = st.columns(2)

with feat_col1:
    st.markdown("""
    <div style='background:#1E3A5F; border-radius:12px;
    padding:20px; border:1px solid #2E5A8E; min-height:340px;'>
    <div style='font-size:11px; text-transform:uppercase;
    letter-spacing:1.5px; color:#7BA3C8; margin-bottom:12px;'>
    10 ENGINEERED PHYSICS FEATURES
    </div>
    <div style='display:grid; grid-template-columns:1fr 1fr; gap:16px;'>
      <div style='font-size:13px; color:white; line-height:1.8;'>
        <span style='color:#2ECC71;'>●</span> Chlorophyll level<br>
        <span style='color:#2ECC71;'>●</span> 8-week rolling mean<br>
        <span style='color:#2ECC71;'>●</span> 8-week volatility<br>
        <span style='color:#2ECC71;'>●</span> Week-over-week slope<br>
        <span style='color:#2ECC71;'>●</span> Log-ratio growth rate r_t
      </div>
      <div style='font-size:13px; color:white; line-height:1.8;'>
        <span style='color:#2ECC71;'>●</span> Discrete acceleration a_t<br>
        <span style='color:#2ECC71;'>●</span> EWMA fast/slow momentum<br>
        <span style='color:#2ECC71;'>●</span> 26-week causal z-score<br>
        <span style='color:#2ECC71;'>●</span> Temp_Delta stratification<br>
        <span style='color:#2ECC71;'>●</span> Sal_Delta gradient
      </div>
    </div>
    <div style='font-size:11px; color:#7BA3C8; margin-top:14px; line-height:1.5;'>
    Features capture bloom momentum, not just absolute
    chlorophyll level. The model distinguishes building
    from stable from decaying conditions.
    </div>
    </div>
    """, unsafe_allow_html=True)

with feat_col2:
    st.markdown("""
    <div style='background:#1E3A5F; border-radius:12px;
    padding:20px; border:1px solid #2E5A8E; min-height:340px;'>
    <div style='font-size:11px; text-transform:uppercase;
    letter-spacing:1.5px; color:#7BA3C8; margin-bottom:12px;'>
    HONEST SCOPE AND FUTURE WORK
    </div>
    <div style='font-size:13px; color:white; line-height:1.7;'>
      <span style='color:#E74C3C;'>●</span> 32% recall: most anomaly weeks are missed<br>
      <span style='color:#E74C3C;'>●</span> True bloom trigger is subsurface nitrate flux, invisible to surface sensors<br>
      <span style='color:#E74C3C;'>●</span> 27 positive training examples across 18 years<br>
      <span style='color:#E74C3C;'>●</span> Lead time is often limited to same-week or during-event detection<br><br>
      <span style='color:#2ECC71;'>●</span> 5.1x separation: true bloom weeks receive much higher anomaly probability than normal weeks<br>
      <span style='color:#2ECC71;'>●</span> 2024 June anomaly window: 2-week early detection<br>
      <span style='color:#2ECC71;'>●</span> 2024 November event: 79% probability at peak<br>
      <span style='color:#2ECC71;'>●</span> Targets a gap in local weekly L. polyedra early warning<br><br>
      <span style='color:#F39C12;'>●</span> Sub-weekly physical sensors to close lead time gap<br>
      <span style='color:#F39C12;'>●</span> Camera image labels as automated training data<br>
      <span style='color:#F39C12;'>●</span> Expansion to other Southern California Bight sites<br>
      <span style='color:#F39C12;'>●</span> Nitrate proxy features from glider network data
    </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div class='section-header'>Historical Validation</div>
<div class='section-title'>2010-2020 Bloom Replay</div>
<div class='section-desc'>
Scroll through the offline Scripps Pier record and compare
ground truth against the model's next-week anomaly signal.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='story-banner'>
<strong style='color:white;'>Why this matters:</strong>
<span style='color:#7BA3C8;'>
Always pair prediction with ground truth. The left side
shows what was measured in the ocean that week. The right
side shows what the model predicted for the next 7 days.
</span>
</div>
""", unsafe_allow_html=True)

historical_replay = build_historical_replay()
replay_left, replay_right = st.columns([1, 2])
replay_year_options = sorted(historical_replay["year"].unique().tolist())

with replay_left:
    replay_year = st.selectbox(
        "Replay year",
        options=replay_year_options,
        index=replay_year_options.index(2020),
    )
    replay_year_df = historical_replay.loc[
        historical_replay["year"] == replay_year
    ].copy()
    replay_dates = replay_year_df["date_label"].tolist()
    default_replay_date = "2020-05-04" if replay_year == 2020 and "2020-05-04" in replay_dates else replay_dates[0]
    selected_date = st.select_slider(
        "Replay week",
        options=replay_dates,
        value=default_replay_date,
    )

selected = replay_year_df.loc[replay_year_df["date_label"] == selected_date].iloc[0]

with replay_right:
    st.markdown(f"""
    <div class='replay-card'>
      <div style='font-size:11px; color:#7BA3C8;
      text-transform:uppercase; letter-spacing:2px;'>
      Week of {selected_date}
      </div>
      <div style='display:grid; grid-template-columns:1fr 1fr; gap:20px; margin-top:16px; text-align:left;'>
        <div style='background:rgba(255,255,255,0.04); border-radius:10px; padding:18px; min-height:170px;'>
          <div style='font-size:10px; color:#7BA3C8; text-transform:uppercase; letter-spacing:1.5px; margin-bottom:10px;'>
          What happened in the ocean
          </div>
          <div style='font-size:22px; color:white; font-weight:700; line-height:1.2;'>
          {selected["observed_title"]}
          </div>
          <div style='font-size:13px; color:#7BA3C8; margin-top:10px; line-height:1.5;'>
          {selected["observed_detail"]}
          </div>
        </div>
        <div style='background:rgba(255,255,255,0.04); border-radius:10px; padding:18px; min-height:170px; text-align:center;'>
          <div style='font-size:10px; color:#7BA3C8; text-transform:uppercase; letter-spacing:1.5px; margin-bottom:10px;'>
          What the model predicted
          </div>
          <div class='replay-prob' style='color:{selected["model_color"]}; margin-top:0;'>
          {selected["Prob_Hazard"]*100:.0f}%
          </div>
          <div style='font-size:16px; color:white; font-weight:600;'>
          {selected["model_phase"]}
          </div>
          <div style='font-size:13px; color:#7BA3C8; margin-top:8px; line-height:1.5;'>
          {selected["model_detail"]}
          </div>
        </div>
      </div>
      <div style='font-size:12px; color:#7BA3C8; margin-top:16px;'>
      Ground truth on the left. Next-week anomaly probability on the right.
      </div>
    </div>
    """, unsafe_allow_html=True)

    if selected["event_note"]:
        st.markdown(f"""
        <div class='event-annotation'>
        {selected["event_note"]}
        </div>
        """, unsafe_allow_html=True)

time.sleep(10)
st.rerun()
