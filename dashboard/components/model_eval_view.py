"""
Streamlit Model Evaluation & Comparative Analytics View.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from PIL import Image

def render_model_eval_view(results_dir: Path, figures_dir: Path) -> None:
    """Renders machine learning performance metrics and comparative evaluation plots."""
    st.subheader("📈 Machine Learning Model Evaluation & Research Results")

    runs = sorted(
        (path for path in results_dir.iterdir()
         if path.is_dir() and (path / "experiment_metadata.json").exists()
         and (path / "metrics_summary.csv").exists()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ) if results_dir.exists() else []
    if runs:
        selected_run = st.selectbox("Evaluation run", runs, format_func=lambda path: path.name)
        results_dir = selected_run
        figures_dir = selected_run / "figures"
        st.caption("Results belong to the selected recorded experiment, not necessarily the currently selected plant.")
    else:
        st.warning("These legacy results do not have experiment metadata and may not correspond to the current dataset or model.")

    summary_csv = results_dir / "metrics_summary.csv"
    if summary_csv.exists():
        df_comp = pd.read_csv(summary_csv)
        st.markdown("### Model Performance Metrics Benchmark")
        st.dataframe(df_comp.style.highlight_min(axis=0, subset=['MAE', 'RMSE'], color='#c8e6c9').highlight_max(axis=0, subset=['R2'], color='#c8e6c9'), width='stretch')
    else:
        st.info("Metrics summary CSV not found. Please run main.py or click 'Run Evaluation Pipeline' in sidebar.")

    st.markdown("---")
    st.markdown("### Comparative Performance Visualisations")

    fig_act_vs_pred = figures_dir / "actual_vs_predicted.png"
    fig_residuals = figures_dir / "residuals_comparison.png"
    fig_loss = figures_dir / "lstm_training_loss.png"

    col1, col2 = st.columns(2)
    with col1:
        if fig_act_vs_pred.exists():
            st.image(str(fig_act_vs_pred), caption="Observed vs predicted height", width='stretch')
    with col2:
        if fig_residuals.exists():
            st.image(str(fig_residuals), caption="Residual Distributions & Error Scatter", width='stretch')

    if fig_loss.exists():
        st.image(str(fig_loss), caption="Stacked LSTM Training and Validation Loss Convergence", width='stretch')
