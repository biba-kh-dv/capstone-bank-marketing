"""Pipeline training end-to-end untuk mereproduksi eksperimen Capstone."""
from pathlib import Path
import joblib
import pandas as pd

from preprocessing import load_bank_data, split_and_preprocess
from feature_selection import select_feature_count
from models import random_oversample, build_random_forest, build_mlp
from evaluation import compare_models, confusion_matrix_table


def main():
    root = Path(__file__).resolve().parents[1]
    data_path = root / "dataset" / "raw" / "bank-full.csv"
    results_dir = root / "results"
    models_dir = root / "models"
    results_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    df = load_bank_data(data_path)
    data = split_and_preprocess(df)
    rfe, selected_names, rfe_results, _ = select_feature_count(
        data["X_train_processed"], data["y_train"], data["feature_names"]
    )
    X_train_sel = rfe.transform(data["X_train_processed"])
    X_test_sel = rfe.transform(data["X_test_processed"])
    X_train_bal, y_train_bal = random_oversample(X_train_sel, data["y_train"])

    rf = build_random_forest()
    rf.fit(X_train_bal, y_train_bal)
    mlp = build_mlp()
    mlp.fit(X_train_bal, y_train_bal)

    rf_pred = rf.predict(X_test_sel)
    rf_prob = rf.predict_proba(X_test_sel)[:, 1]
    mlp_pred = mlp.predict(X_test_sel)
    mlp_prob = mlp.predict_proba(X_test_sel)[:, 1]

    metrics = compare_models(data["y_test"], rf_pred, rf_prob, mlp_pred, mlp_prob)
    cm = confusion_matrix_table(data["y_test"], rf_pred, mlp_pred)
    importance = pd.DataFrame({
        "Fitur": selected_names,
        "Importance": rf.feature_importances_,
    }).sort_values("Importance", ascending=False)

    rfe_results.to_csv(results_dir / "rfe_feature_selection.csv", index=False)
    metrics.to_csv(results_dir / "model_evaluation.csv", index=False)
    cm.to_csv(results_dir / "confusion_matrix.csv", index=False)
    importance.to_csv(results_dir / "feature_importance.csv", index=False)

    bundle = {
        "preprocessor": data["preprocessor"],
        "rfe": rfe,
        "model": rf,
        "candidate_features": data["candidate_features"],
        "selected_features": list(selected_names),
        "threshold": 0.5,
        "model_name": "Random Forest",
    }
    joblib.dump(bundle, models_dir / "bank_marketing_rf_bundle.joblib")
    print(metrics.to_string(index=False))
    print(f"\nModel disimpan di: {models_dir / 'bank_marketing_rf_bundle.joblib'}")


if __name__ == "__main__":
    main()
