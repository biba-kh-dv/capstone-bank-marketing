"""Fungsi prediksi untuk model deployment yang tersimpan."""
import joblib
import numpy as np
import pandas as pd


def load_bundle(model_path):
    return joblib.load(model_path)


def predict_customers(customer_data: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Prediksi calon nasabah; input harus punya 11 kolom sumber."""
    new_data = pd.DataFrame(customer_data).copy()
    required = bundle["candidate_features"]
    missing = [c for c in required if c not in new_data.columns]
    if missing:
        raise ValueError(f"Atribut belum tersedia: {missing}")
    new_data = new_data[required].copy()
    for col in ["age", "balance", "pdays", "previous"]:
        new_data[col] = pd.to_numeric(new_data[col], errors="coerce")
    never_contacted = new_data["pdays"].eq(-1)
    new_data["never_contacted_before"] = never_contacted.astype(int)
    new_data.loc[never_contacted, "pdays"] = np.nan

    processed = bundle["preprocessor"].transform(new_data)
    selected = bundle["rfe"].transform(processed)
    probabilities = bundle["model"].predict_proba(selected)[:, 1]
    threshold = float(bundle.get("threshold", 0.5))
    predictions = probabilities >= threshold
    result = pd.DataFrame({
        "Probabilitas Yes (%)": (probabilities * 100).round(2),
        "Prediksi": np.where(predictions, "Berlangganan", "Tidak Berlangganan"),
    }, index=new_data.index)
    return result.sort_values("Probabilitas Yes (%)", ascending=False)
