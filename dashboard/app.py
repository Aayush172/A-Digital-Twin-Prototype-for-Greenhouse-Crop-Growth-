"""
Streamlit Web Dashboard for Greenhouse Digital Twin & Crop Growth Prediction.
"""

import sys
from pathlib import Path

# Add project root directory to path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st
import pandas as pd

from config.settings import paths, sim_config
from digital_twin.sensor_simulator import SensorSimulator
from digital_twin.twin import GreenhouseDigitalTwin
from digital_twin.state import DigitalTwinState
from dashboard.components.metrics_cards import render_metrics_cards
from dashboard.components.twin_view import render_twin_telemetry_view
from dashboard.components.lsystem_view import render_lsystem_view
from dashboard.components.model_eval_view import render_model_eval_view
from dashboard.components.rl_view import render_rl_view

st.set_page_config(
    page_title="Greenhouse Digital Twin Prototype",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1b5e20;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555555;
        margin-bottom: 20px;
    }
    .stMetric {
        background-color: #f1f8e9;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🌿 Greenhouse Digital Twin Prototype</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Crop Growth Prediction using Sensor Data & Stacked LSTM Networks | MSc Artificial Intelligence Capstone Project</div>', unsafe_allow_html=True)

# -------------------------------------------------------------
# Sidebar Controls
# -------------------------------------------------------------
st.sidebar.title("🎛️ Dataset Controls")

model_choice = st.sidebar.selectbox(
    "Select Prediction Model",
    ["Stacked LSTM Network", "Linear Regression (Baseline)"]
)

# The loader caches its processed CSV on disk; avoid retaining stale schemas in Streamlit memory.
def get_real_sensor_data():
    simulator = SensorSimulator()
    return simulator.load_from_zenodo_tomato(data_dir=paths.raw_data_dir)

df_dataset = get_real_sensor_data()

if df_dataset is None or df_dataset.empty:
    st.error(
        "Unable to load observed Zenodo tomato data. Check your internet connection and the Zenodo record."
    )
    st.stop()

plant_ids = sorted(df_dataset["plant_id"].unique())
selected_plant = st.sidebar.selectbox("Plant ID", plant_ids)
df_plant = (
    df_dataset[df_dataset["plant_id"] == selected_plant]
    .sort_values("timestamp")
    .reset_index(drop=True)
)
st.caption(
    "Data source: Zenodo 2023-2025 measured tomato growth with preceding seven-day "
    "sensor averages; unsupported sensor groups are excluded "
    f"({len(df_dataset)} matched records; {len(plant_ids)} plant-season IDs)."
)

# Timeline Step Slider
max_step = len(df_plant) - 1
selected_step = st.sidebar.slider(
    "Observed Growth Date",
    min_value=0,
    max_value=max_step,
    value=max_step
)

# Construct Instantaneous State
current_row = df_plant.iloc[selected_step]
current_state = DigitalTwinState(
    timestamp=str(current_row['timestamp']),
    temperature=float(current_row['temperature']),
    humidity=float(current_row['humidity']),
    co2=float(current_row['co2']),
    light_intensity=float(current_row['light_intensity']),
    plant_height=float(current_row['plant_height']),
    step=int(current_row['step'])
)

measurement_date = pd.Timestamp(current_row["timestamp"])
sensor_window_start = pd.Timestamp(current_row["sensor_window_start"])
sensor_window_end = measurement_date - pd.Timedelta(days=1)
st.caption(
    f"Plant-season {selected_plant} | Growth measured {measurement_date:%Y-%m-%d} | "
    f"Sensor window {sensor_window_start:%Y-%m-%d} to {sensor_window_end:%Y-%m-%d}"
)

# -------------------------------------------------------------
# Top Metric Cards
# -------------------------------------------------------------
render_metrics_cards(current_state)

st.markdown("---")

# -------------------------------------------------------------
# Navigation Tabs
# -------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Digital Twin & Sensor Telemetry",
    "🪴 Procedural L-System Plant Growth",
    "📈 Model Predictions & MSc Evaluation",
    "🤖 RL Environmental Control"
])

with tab1:
    df_history_sub = df_plant.iloc[:selected_step + 1]
    render_twin_telemetry_view(df_history_sub)

with tab2:
    render_lsystem_view(current_state.plant_height)

with tab3:
    render_model_eval_view(paths.results_dir, paths.figures_dir)

with tab4:
    render_rl_view(paths.results_dir, paths.models_dir, current_state)
