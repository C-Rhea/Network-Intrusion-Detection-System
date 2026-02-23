import streamlit as st
import pandas as pd
import numpy as np
import time
import altair as alt
from inference import AnomalyDetector
from data_loader import DataLoader

# Page Config
st.set_page_config(
    page_title="Real-Time Anomaly Detection",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #1e1e1e;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #333;
    }
    .anomaly-alert {
        background-color: #5a1a1a;
        color: #ffcccc;
        padding: 15px;
        border-radius: 8px;
        font-weight: bold;
        text-align: center;
        border: 1px solid #ff0000;
        font-size: 20px;
    }
    .normal-status {
        background-color: #1a5a1a;
        color: #ccffcc;
        padding: 15px;
        border-radius: 8px;
        font-weight: bold;
        text-align: center;
        border: 1px solid #00ff00;
        font-size: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Title and Description
st.title("🛡️ Network Traffic Anomaly Detection")
st.markdown("Real-time monitoring using VAE. Live streaming simulated data.")

# Sidebar Controls
st.sidebar.header("Configuration")
model_type = st.sidebar.selectbox("Model Type", ["baseline", "lightweight"])
refresh_rate = st.sidebar.slider("Refresh Rate (sec)", 0.1, 2.0, 0.2)
viz_window_size = st.sidebar.slider("Visualization Window", 50, 500, 200)
smoothing = st.sidebar.slider("Smoothing Factor", 0.0, 0.99, 0.5)

start_button = st.sidebar.button("Start / Restart Simulation")

# Initialize Session State
if 'detector' not in st.session_state:
    st.session_state.detector = None
if 'data_gen' not in st.session_state:
    st.session_state.data_gen = None
if 'history' not in st.session_state:
    st.session_state.history = []
if 'anomalies' not in st.session_state:
    st.session_state.anomalies = 0

# Load Resources
@st.cache_resource
def load_resources(m_type):
    detector = AnomalyDetector(model_type=m_type)
    loader = DataLoader() 
    # Load test data to simulate stream
    _, _, X_test_scaled, _, _ = loader.load_and_preprocess()
    return detector, X_test_scaled

# Load on start
if start_button:
    st.session_state.detector, X_test = load_resources(model_type)
    st.session_state.data_gen = DataLoader().get_sliding_window_generator(
        X_test, window_size=50, stride=1, batch_size=1
    )
    st.session_state.history = []
    st.session_state.anomalies = 0
    st.session_state.running = True
else:
    if 'running' not in st.session_state:
        st.session_state.running = False

# Layout
col1, col2 = st.columns([3, 1])

chart_placeholder = col1.empty()
metrics_placeholder = col2.empty()

if st.session_state.running and st.session_state.detector:
    # Use a loop here instead of stale rerun
    while True:
        try:
            batch = next(st.session_state.data_gen)
            window = batch[0]
            
            # Predict
            result = st.session_state.detector.predict(window)
            error = result['error']
            threshold = result['threshold']
            is_anomaly = result['is_anomaly']
            
# Visualize
            
            # Update History
            if smoothing > 0 and len(st.session_state.history) > 0:
                last_val = st.session_state.history[-1]
                smoothed_error = smoothing * last_val + (1 - smoothing) * error
                st.session_state.history.append(smoothed_error)
            else:
                st.session_state.history.append(error)

            if len(st.session_state.history) > viz_window_size:
                st.session_state.history.pop(0)

            if is_anomaly:
                st.session_state.anomalies += 1

            # --- ALTAIR CHART ---
            # Prepare Data
            df = pd.DataFrame({
                'Step': range(len(st.session_state.history)),
                'Error': st.session_state.history
            })
            
            # Base Chart
            base = alt.Chart(df).encode(
                x=alt.X('Step', axis=alt.Axis(title='Time Steps', tickMinStep=1))
            )

            # Determine Y-Axis Scale
            # Dynamic but stable max: at least 2x threshold, or slightly above max history
            current_max = max(st.session_state.history) if st.session_state.history else 0.1
            y_max = max(threshold * 2, current_max * 1.1)
            
            # Error Line
            line = base.mark_line(color='#00CC96', strokeWidth=2).encode(
                y=alt.Y('Error', scale=alt.Scale(domain=[0, y_max]), axis=alt.Axis(title='Reconstruction Error')),
                tooltip=['Step', 'Error']
            )
            
            # Threshold Rule
            rule = alt.Chart(pd.DataFrame({'threshold': [threshold]})).mark_rule(
                color='#FF4B4B', strokeDash=[5, 5], strokeWidth=2
            ).encode(
                y='threshold'
            )
            
            # Combine
            chart = (line + rule).properties(
                height=400,
                title="Live Anomaly Score vs Threshold"
            ).configure_axis(
                grid=True,
                gridColor='#333'
            ).configure_view(
                strokeWidth=0
            )

            chart_placeholder.altair_chart(chart, use_container_width=True)
            
            # --- METRICS & ALERTS ---
            with metrics_placeholder.container():
                if is_anomaly:
                    st.markdown('<div class="anomaly-alert">⚠️ ANOMALY DETECTED</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="normal-status">✅ NORMAL TRAFFIC</div>', unsafe_allow_html=True)
                
                st.markdown("### Statistics")
                st.metric("Total Anomalies", st.session_state.anomalies)
                st.metric("Current Error", f"{error:.4f}", delta_color="inverse")
                st.metric("Threshold", f"{threshold:.4f}")
            
            time.sleep(refresh_rate)
            
        except StopIteration:
            st.success("Simulation Complete")
            st.session_state.running = False
            break
        except Exception as e:
            st.error(f"Error: {e}")
            break
else:
    st.info("Click 'Start / Restart Simulation' to begin.")

