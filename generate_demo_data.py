"""Generate synthetic demo telemetry. These are NOT real transformer measurements."""
from pathlib import Path
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 600
timestamps = pd.date_range("2026-01-01", periods=N, freq="15min", tz="UTC")
states = RNG.choice(["Normal", "Warning", "Critical"], size=N, p=[0.65, 0.25, 0.10])

temperature = np.empty(N)
current = np.empty(N)
voltage = np.empty(N)
humidity = RNG.normal(48, 8, N).clip(20, 80)

for i, state in enumerate(states):
    if state == "Normal":
        temperature[i] = RNG.normal(48, 4)
        current[i] = RNG.normal(5.0, 0.8)
        voltage[i] = RNG.normal(230, 4)
    elif state == "Warning":
        temperature[i] = RNG.normal(67, 5)
        current[i] = RNG.normal(7.0, 0.9)
        voltage[i] = RNG.normal(224, 7)
    else:
        temperature[i] = RNG.normal(88, 6)
        current[i] = RNG.normal(9.0, 1.0)
        voltage[i] = RNG.normal(210, 10)

df = pd.DataFrame({
    "timestamp": timestamps.astype(str),
    "transformer_id": "DEMO_TRANSFORMER_001",
    "temperature_c": temperature.round(2),
    "current_a": current.round(2),
    "voltage_v": voltage.round(2),
    "humidity_pct": humidity.round(2),
    "health_label": states,
    "data_source": "SYNTHETIC_DEMO_NOT_REAL_MEASUREMENTS"
})
out = Path(__file__).parent / "data" / "demo_transformer_telemetry.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Created {len(df)} synthetic demo records at {out}")
print("NOTICE: Synthetic data only; do not represent as physical transformer readings.")
