from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
DATA = BASE / "data" / "demo_transformer_telemetry.csv"
MODEL = BASE / "models" / "transformer_health_model.joblib"
FEATURES = ["temperature_c", "current_a", "voltage_v", "humidity_pct"]

st.set_page_config(page_title="Transformer Health Monitor", page_icon="⚡", layout="wide")
st.title("⚡ Transformer Health Prediction Using IoT Telemetry")
st.caption("Academic prototype dashboard | Aksh Choudhary | Roll No. 2300320210009")
st.warning(
    "DEMO MODE: The included records are synthetic, not physical transformer readings. "
    "This dashboard is not a certified protection or diagnostic system."
)

if not DATA.exists():
    st.error("Demo data not found. Run: python generate_demo_data.py")
    st.stop()
df = pd.read_csv(DATA)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

if MODEL.exists():
    model = joblib.load(MODEL)
else:
    st.info("Model not found. Run `python train_model.py` before using predictions.")
    model = None

st.subheader("Latest telemetry (synthetic demonstration)")
latest = df.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Temperature", f"{latest.temperature_c:.1f} °C")
c2.metric("Current", f"{latest.current_a:.2f} A")
c3.metric("Voltage", f"{latest.voltage_v:.1f} V")
c4.metric("Humidity", f"{latest.humidity_pct:.1f} %")

if model is not None:
    input_df = pd.DataFrame([{
        "temperature_c": float(latest.temperature_c),
        "current_a": float(latest.current_a),
        "voltage_v": float(latest.voltage_v),
        "humidity_pct": float(latest.humidity_pct)
    }], columns=FEATURES)
    prediction = model.predict(input_df)[0]
    st.subheader("Demonstration model output")
    st.metric("Estimated category for latest demo row", str(prediction))
    st.caption("This is a model prediction on synthetic demo data, not a real equipment diagnosis.")

st.subheader("Telemetry trends")
plot_df = df.tail(150).set_index("timestamp")
for col, label in [
    ("temperature_c", "Temperature (°C)"),
    ("current_a", "Current (A)"),
    ("voltage_v", "Voltage (V)")
]:
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(plot_df.index, plot_df[col])
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Recent records")
st.dataframe(df.tail(20), use_container_width=True)

st.subheader("Manual what-if prediction")
if model is not None:
    with st.form("prediction_form"):
        temp = st.number_input("Temperature (°C)", min_value=-20.0, max_value=200.0, value=55.0)
        amps = st.number_input("Current (A)", min_value=0.0, max_value=1000.0, value=5.0)
        volts = st.number_input("Voltage (V)", min_value=0.0, max_value=100000.0, value=230.0)
        humid = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
        submitted = st.form_submit_button("Predict demo category")
    if submitted:
        sample = pd.DataFrame([[temp, amps, volts, humid]], columns=FEATURES)
        st.info(f"Model output: **{model.predict(sample)[0]}**")
        st.caption("Illustrative model output only. Do not use for operational decisions.")
