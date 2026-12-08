# Transformer Health Prediction Using IoT Telemetry

**Student:** Aksh Choudhary  
**Roll Number:** 2300320210009  
**Institution:** ABES Engineering College, Ghaziabad  
**Department:** Electrical and Electronics Engineering  
**Academic Session (as stated in report):** 2024–2027

## Project status and data notice

This repository is a **working academic demonstration template**. The included CSV is synthetically generated demo data. It is not measured from a physical transformer and must not be described as real field data. The model results are only demonstration results on synthetic data. Replace the demo data with authorised, documented laboratory or historical data before claiming experimental performance.

The dashboard is a locally hosted application. It is **not a public live dashboard** until deployed to a hosting service and configured. The ESP32 sketch is a starter firmware example and requires compatible, correctly rated sensors and safe isolated interfaces.

## Project contents

- `app.py` — Streamlit dashboard with telemetry plots and model prediction.
- `train_model.py` — creates a demonstration dataset, trains a Random Forest pipeline and reports evaluation metrics.
- `generate_demo_data.py` — generates clearly labelled synthetic telemetry.
- `data/demo_transformer_telemetry.csv` — generated synthetic data.
- `models/` — model output is created here after training.
- `firmware/esp32_telemetry.ino` — ESP32 MQTT starter sketch; configure sensor interfaces and broker.
- `requirements.txt` — Python dependencies.
- `docs/TESTING_AND_SUBMISSION.md` — test procedure and submission checklist.

## Requirements

- Python 3.10 or later
- pip
- Internet/Wi-Fi for MQTT transmission (only if using the ESP32 sketch)
- Optional: ESP32 board and compatible sensors with isolated, properly rated interfaces

## Run locally

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate clearly labelled demo data
python generate_demo_data.py

# 4. Train and evaluate the demonstration model
python train_model.py

# 5. Start the dashboard
streamlit run app.py
```

The dashboard normally opens at `http://localhost:8501` on the computer running it. This local address is not accessible publicly unless the app is deployed.

## GitHub upload

1. Create a new GitHub repository, for example `transformer-health-prediction-iot`.
2. Upload all files and folders from this project.
3. Commit the files.
4. Copy the repository URL and add it to your assignment submission.
5. Do not upload passwords, Wi-Fi credentials, private broker tokens, or other secrets.

## Dashboard hosting

To provide a public dashboard link, deploy the repository using a hosting service that supports Streamlit (for example, Streamlit Community Cloud, subject to its current availability and terms). Configure the app entry point as `app.py`. Test the public URL in a private/incognito browser window before submitting it.

## Safety

Never connect an ESP32 or a development board directly to high-voltage transformer terminals. Use properly rated isolated transducers, approved laboratory equipment, and qualified supervision. This prototype is not a protection relay and must not be used to control or protect a real transformer.

## What must be replaced/verified before final submission

- Replace demo data with actual authorised measurements if available, or clearly state that the demonstration uses synthetic data.
- Record actual sensor models, calibration details, sampling interval, and test setup.
- Run all tests and report actual measured outcomes only.
- Add genuine screenshots of your running dashboard and terminal output.
- Add your real GitHub repository URL and deployed dashboard URL to the submission form.
- Add your guide's correct name and confirm the college's prescribed report format.
