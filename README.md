# La Jolla Red Tide Sentinel

Low-cost edge warning system for harmful algal blooms at La Jolla Cove.

The project combines:
- a Streamlit dashboard for the live demo
- a Random Forest anomaly model trained on weekly Scripps Pier HAB data
- an Arduino edge node for local turbidity and temperature sensing
- a webcam-based visual check for normal vs bloom-like water conditions

## Run The Demo

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the dashboard:

```bash
python -m streamlit run dashboard.py
```

3. Optional hardware checks:

```bash
python -m scripts.verify_serial_link --port COM3
python camera_bridge.py
```

## Core Files

- `dashboard.py` - main Streamlit app and demo UI
- `inference.py` - live feature construction and model inference
- `serial_bridge.py` - Arduino serial reader and phase sender
- `camera_bridge.py` - webcam classification for live visual state
- `arduino/la_jolla_edge_node/la_jolla_edge_node.ino` - Arduino sketch

## Data

Project datasets live in `data/`:

- `data/CalCOFI_Database_194903-202105_csv_16October2023/HABs-ScrippsPier_c7d4_7888_9627.csv`
- `data/LaJolla_TEMP_1916-202512.csv`
- `data/LaJolla_SALT_1916-202512.csv`

## Scripts

Build, training, and validation scripts live in `scripts/`.

Common entry points:

```bash
python -m scripts.build_labels
python -m scripts.build_targets
python -m scripts.train_baseline
python -m scripts.evaluate_2020_window
python -m scripts.binary_retrain_protocol
```

## Hardware

The live demo uses:

- Arduino Uno Q
- photoresistor turbidity setup
- thermistor
- Logitech webcam
- serial bridge back to the dashboard

## Project Structure

```text
.
├─ README.md
├─ requirements.txt
├─ dashboard.py
├─ inference.py
├─ serial_bridge.py
├─ camera_bridge.py
├─ project_paths.py
├─ arduino/
├─ data/
├─ scripts/
├─ demo-assets/
├─ docs/
└─ archive/
```

## Submission Notes

- Main demo entry point: `dashboard.py`
- Main hardware sketch: `arduino/la_jolla_edge_node/la_jolla_edge_node.ino`
- Model/data prep code: `scripts/`
- Datasets used in the build: `data/`
