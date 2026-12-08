from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Transformer Health Prediction Using IoT Telemetry
# Student: Aksh Choudhary | Roll No.: 2300320210009
# ------------------------------------------------------------

st.set_page_config(
    page_title="Transformer Health Prediction Using IoT",
    page_icon="⚡",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATHS = [
    BASE_DIR / "data" / "demo_transformer_telemetry.csv",
    BASE_DIR / "demo_transformer_telemetry.csv",
]

FEATURES = ["temperature_c", "current_a", "voltage_v", "humidity_pct"]
REQUIRED_COLUMNS = FEATURES + ["health_label"]


def make_demo_data(rows=600):
    """Create clearly labelled synthetic data for software demonstration only."""
    rng = np.random.default_rng(42)
    states = rng.choice(
        ["Normal", "Warning", "Critical"],
        size=rows,
        p=[0.65, 0.25, 0.10]
    )

    temperature = np.zeros(rows)
    current = np.zeros(rows)
    voltage = np.zeros(rows)

    for i, state in enumerate(states):
        if state == "Normal":
            temperature[i] = rng.normal(48, 4)
            current[i] = rng.normal(5.0, 0.8)
            voltage[i] = rng.normal(230, 4)
        elif state == "Warning":
            temperature[i] = rng.normal(67, 5)
            current[i] = rng.normal(7.0, 0.9)
            voltage[i] = rng.normal(224, 7)
        else:
            temperature[i] = rng.normal(88, 6)
            current[i] = rng.normal(9.0, 1.0)
            voltage[i] = rng.normal(210, 10)

    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-01-01", periods=rows, freq="15min", tz="UTC"
        ).astype(str),
        "transformer_id": "DEMO_TRANSFORMER_001",
        "temperature_c": temperature.round(2),
        "current_a": current.round(2),
        "voltage_v": voltage.round(2),
        "humidity_pct": rng.normal(48, 8, rows).clip(20, 80).round(2),
        "health_label": states,
        "data_source": "SYNTHETIC_DEMO_NOT_REAL_MEASUREMENTS"
    })


def load_data():
    # First try the expected CSV locations in the GitHub repository.
    for path in DATA_PATHS:
        if path.is_file():
            return pd.read_csv(path), f"CSV file: {path.relative_to(BASE_DIR)}"

    # Allow the user to upload a CSV directly through the dashboard.
    uploaded = st.sidebar.file_uploader(
        "Upload telemetry CSV",
        type=["csv"],
        help="CSV must include temperature_c, current_a, voltage_v, "
             "humidity_pct and health_label columns."
    )
    if uploaded is not None:
        return pd.read_csv(uploaded), "User-uploaded CSV"

    # If no file exists, offer clearly marked synthetic demo data.
    st.sidebar.info("No CSV found in the repository.")
    if st.sidebar.button("Load built-in synthetic demo data"):
        return make_demo_data(), "Built-in synthetic demo data"

    return None, None


def validate_data(df):
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        st.error("CSV is missing required columns: " + ", ".join(missing))
        st.write("Required columns:", ", ".join(REQUIRED_COLUMNS))
        st.stop()

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=FEATURES + ["health_label"]).copy()
    if df.empty:
        st.error("No usable rows found. Check that the CSV contains numeric readings.")
        st.stop()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="coerce", utc=True
        )
    return df


def train_demo_model(df):
    """Train a model only when scikit-learn is installed and labels are available."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score

        X = df[FEATURES]
        y = df["health_label"].astype(str)

        if y.nunique() < 2 or len(df) < 10:
            return None, None

        # This is a demonstration split. For real time-series/equipment data,
        # use chronological or equipment-grouped validation.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced"
            )
        )
        model.fit(X_train, y_train)
        score = accuracy_score(y_test, model.predict(X_test))
        return model, score
    except Exception as exc:
        st.warning(f"Model training is unavailable: {exc}")
        return None, None


st.title("⚡ Transformer Health Prediction Using IoT Telemetry")
st.caption(
    "Academic prototype dashboard | Aksh Choudhary | "
    "Roll No. 2300320210009 | ABES Engineering College"
)

st.warning(
    "DEMO / EDUCATIONAL USE ONLY: Synthetic readings are not measurements from "
    "a physical transformer. This prototype is not a certified protection, "
    "safety or diagnostic system."
)

df, source = load_data()

if df is None:
    st.error(
        "Telemetry data file was not found. Upload a CSV using the sidebar, "
        "or select 'Load built-in synthetic demo data'."
    )
    st.info(
        "For GitHub, place the file at "
        "`data/demo_transformer_telemetry.csv` relative to app.py."
    )
    st.stop()

df = validate_data(df)
st.success(f"Data loaded successfully: {len(df)} usable records | Source: {source}")

# Train a demonstration model from the labels in the loaded data.
model, demo_accuracy = train_demo_model(df)

st.subheader("Latest telemetry")
latest = df.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Temperature", f"{latest['temperature_c']:.1f} °C")
c2.metric("Current", f"{latest['current_a']:.2f} A")
c3.metric("Voltage", f"{latest['voltage_v']:.1f} V")
c4.metric("Humidity", f"{latest['humidity_pct']:.1f} %")

if model is not None:
    latest_input = pd.DataFrame(
        [[latest[col] for col in FEATURES]],
        columns=FEATURES
    )
    prediction = model.predict(latest_input)[0]
    st.subheader("Machine-learning demonstration")
    p1, p2 = st.columns(2)
    p1.metric("Predicted health category", str(prediction))
    if demo_accuracy is not None:
        p2.metric("Demo holdout accuracy", f"{demo_accuracy * 100:.1f}%")
    st.caption(
        "Accuracy is calculated from the loaded dataset and is not evidence "
        "of real-world transformer fault prediction."
    )
else:
    st.info(
        "A model prediction is unavailable. Check that the dataset has at least "
        "two health labels and enough valid rows."
    )

st.subheader("Telemetry trends")
plot_df = df.copy()
if "timestamp" in plot_df.columns and plot_df["timestamp"].notna().any():
    plot_df = plot_df.dropna(subset=["timestamp"]).sort_values("timestamp").tail(150)
    x_values = plot_df["timestamp"]
    x_label = "Timestamp (UTC)"
else:
    plot_df = plot_df.tail(150)
    x_values = plot_df.index
    x_label = "Record number"

for column, label in [
    ("temperature_c", "Temperature (°C)"),
    ("current_a", "Current (A)"),
    ("voltage_v", "Voltage (V)")
]:
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(x_values, plot_df[column])
    ax.set_xlabel(x_label)
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Health category distribution")
counts = df["health_label"].astype(str).value_counts()
st.bar_chart(counts)

st.subheader("Manual what-if prediction")
if model is not None:
    with st.form("manual_prediction"):
        left, right = st.columns(2)
        with left:
            temp = st.number_input(
                "Temperature (°C)", min_value=-20.0, max_value=200.0, value=55.0
            )
            amps = st.number_input(
                "Current (A)", min_value=0.0, max_value=1000.0, value=5.0
            )
        with right:
            volts = st.number_input(
                "Voltage (V)", min_value=0.0, max_value=100000.0, value=230.0
            )
            humidity = st.number_input(
                "Humidity (%)", min_value=0.0, max_value=100.0, value=50.0
            )
        submitted = st.form_submit_button("Predict demo category")

    if submitted:
        sample = pd.DataFrame(
            [[temp, amps, volts, humidity]],
            columns=FEATURES
        )
        result = model.predict(sample)[0]
        st.info(f"Demonstration model output: **{result}**")
        st.caption(
            "Illustrative output only. Do not use it to operate, protect, "
            "or diagnose real electrical equipment."
        )

st.subheader("Recent telemetry records")
st.dataframe(df.tail(25), use_container_width=True)

st.download_button(
    "Download currently loaded dataset",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="transformer_telemetry_demo.csv",
    mime="text/csv"
)

st.caption(
    "For real experiments, use authorised, calibrated and safely isolated "
    "measurements. Document the sensor model, test conditions and data source."
)
