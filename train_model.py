"""Train a demonstration Random Forest model using labelled CSV data."""
from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

BASE = Path(__file__).parent
DATA = BASE / "data" / "demo_transformer_telemetry.csv"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = ["temperature_c", "current_a", "voltage_v", "humidity_pct"]
TARGET = "health_label"

df = pd.read_csv(DATA)
if TARGET not in df or not set(FEATURES).issubset(df.columns):
    raise ValueError(f"CSV must contain features {FEATURES} and target {TARGET}")
df = df.dropna(subset=[TARGET])
X, y = df[FEATURES], df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

report = classification_report(y_test, pred, output_dict=True, zero_division=0)
results = {
    "data_notice": "SYNTHETIC DEMO DATA ONLY; NOT REAL TRANSFORMER PERFORMANCE",
    "records": int(len(df)),
    "train_records": int(len(X_train)),
    "test_records": int(len(X_test)),
    "features": FEATURES,
    "accuracy_on_synthetic_holdout": float(accuracy_score(y_test, pred)),
    "classification_report": report,
    "confusion_matrix_labels": list(model.classes_),
    "confusion_matrix": confusion_matrix(y_test, pred, labels=model.classes_).tolist()
}
joblib.dump(model, MODEL_DIR / "transformer_health_model.joblib")
(MODEL_DIR / "demo_evaluation.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
print("\nWARNING: These metrics apply only to the synthetic demo dataset.")
