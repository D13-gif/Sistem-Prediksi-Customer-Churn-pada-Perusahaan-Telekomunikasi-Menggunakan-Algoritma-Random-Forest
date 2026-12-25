import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest_pipeline.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

app = Flask(__name__)


def load_resources():
    model = None
    metadata = {}
    dataset = None

    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        with METADATA_PATH.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
    if DATASET_PATH.exists():
        dataset = pd.read_csv(DATASET_PATH)

    return model, metadata, dataset


MODEL, METADATA, DATASET = load_resources()

CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

NUMERIC_LIMITS = {
    "tenure": (0, 100),
    "MonthlyCharges": (0, 500),
    "TotalCharges": (0, 100000),
}


@app.context_processor
def inject_globals():
    return {"active_model": MODEL is not None}


@app.route("/")
def dashboard():
    if DATASET is None:
        return render_template("index.html", dataset_error=True)

    churn_counts = DATASET["Churn"].value_counts().to_dict()
    total = len(DATASET)
    return render_template(
        "index.html",
        total_customers=total,
        churn_counts=churn_counts,
        churn_percentage=round(churn_counts.get("Yes", 0) * 100 / total, 2),
        metadata=METADATA,
    )


@app.route("/dataset")
def dataset_overview():
    if DATASET is None:
        return render_template("dataset.html", dataset_error=True)

    numerical_summary = DATASET[
        ["tenure", "MonthlyCharges", "TotalCharges"]
    ].copy()
    numerical_summary["TotalCharges"] = pd.to_numeric(
        numerical_summary["TotalCharges"], errors="coerce"
    )
    summary = numerical_summary.describe().round(2).reset_index()
    features = [column for column in DATASET.columns if column not in ("customerID", "Churn")]
    return render_template(
        "dataset.html",
        shape=DATASET.shape,
        features=features,
        summary=summary.to_dict("records"),
        churn_counts=DATASET["Churn"].value_counts().to_dict(),
        invalid_total_charges=int(
            pd.to_numeric(DATASET["TotalCharges"], errors="coerce").isna().sum()
        ),
        churn_percentage=round(
            DATASET["Churn"].value_counts(normalize=True).get("Yes", 0) * 100, 2
        ),
    )


@app.route("/evaluation")
def evaluation():
    return render_template("evaluation.html", metadata=METADATA)


@app.route("/feature-importance")
def feature_importance():
    top_features = METADATA.get("top_feature_importance", [])
    return render_template("feature_importance.html", top_features=top_features)


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    result = None
    error = None
    form_data = request.form.to_dict() if request.method == "POST" else {}

    if request.method == "POST":
        if MODEL is None:
            error = "Model belum tersedia. Jalankan notebook terlebih dahulu."
        else:
            try:
                input_data = {
                    "gender": request.form.get("gender", ""),
                    "SeniorCitizen": request.form.get("SeniorCitizen", ""),
                    "Partner": request.form.get("Partner", ""),
                    "Dependents": request.form.get("Dependents", ""),
                    "tenure": request.form.get("tenure", ""),
                    "PhoneService": request.form.get("PhoneService", ""),
                    "MultipleLines": request.form.get("MultipleLines", ""),
                    "InternetService": request.form.get("InternetService", ""),
                    "OnlineSecurity": request.form.get("OnlineSecurity", ""),
                    "OnlineBackup": request.form.get("OnlineBackup", ""),
                    "DeviceProtection": request.form.get("DeviceProtection", ""),
                    "TechSupport": request.form.get("TechSupport", ""),
                    "StreamingTV": request.form.get("StreamingTV", ""),
                    "StreamingMovies": request.form.get("StreamingMovies", ""),
                    "Contract": request.form.get("Contract", ""),
                    "PaperlessBilling": request.form.get("PaperlessBilling", ""),
                    "PaymentMethod": request.form.get("PaymentMethod", ""),
                    "MonthlyCharges": request.form.get("MonthlyCharges", ""),
                    "TotalCharges": request.form.get("TotalCharges", ""),
                }

                for field, options in CATEGORICAL_OPTIONS.items():
                    value = input_data[field]
                    if value not in options:
                        raise ValueError(f"Pilihan {field} tidak valid.")

                senior = input_data["SeniorCitizen"]
                if senior not in ("0", "1"):
                    raise ValueError("Senior Citizen harus bernilai Tidak atau Ya.")
                input_data["SeniorCitizen"] = int(senior)

                for field, (minimum, maximum) in NUMERIC_LIMITS.items():
                    raw_value = input_data[field].strip()
                    if not raw_value:
                        raise ValueError(f"{field} wajib diisi.")
                    try:
                        value = float(raw_value)
                    except (TypeError, ValueError):
                        raise ValueError(f"{field} harus berupa angka.")
                    if not math.isfinite(value) or not minimum <= value <= maximum:
                        raise ValueError(
                            f"{field} harus berada pada rentang {minimum} sampai {maximum}."
                        )
                    if field == "tenure":
                        input_data[field] = float(value)
                    else:
                        input_data[field] = float(value)

                frame = pd.DataFrame([input_data])
                prediction_label = MODEL.predict(frame)[0]
                probabilities = MODEL.predict_proba(frame)[0]
                classes = list(MODEL.classes_)
                probability_map = {
                    str(label): round(float(probability) * 100, 2)
                    for label, probability in zip(classes, probabilities)
                }
                result = {
                    "label": "Churn" if prediction_label == "Yes" else "No Churn",
                    "probabilities": probability_map,
                    "yes_probability": probability_map.get("Yes", 0),
                    "no_probability": probability_map.get("No", 0),
                }
            except (KeyError, ValueError) as exc:
                error = str(exc) or "Input tidak valid."
            except (TypeError, OverflowError):
                error = "Input numerik tidak valid."
            except Exception:
                error = "Prediksi tidak dapat diproses. Periksa kembali input pelanggan."

    return render_template(
        "prediction.html",
        categorical_options=CATEGORICAL_OPTIONS,
        result=result,
        error=error,
        form_data=form_data,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
