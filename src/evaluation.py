"""Metrik evaluasi klasifikasi untuk kelas positif 'yes' (label 1)."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, classification_report,
)


def evaluate_model(name, y_true, y_pred, y_prob):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "Average Precision": average_precision_score(y_true, y_prob),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def compare_models(y_test, rf_pred, rf_prob, mlp_pred, mlp_prob):
    rows = [
        evaluate_model("Random Forest", y_test, rf_pred, rf_prob),
        evaluate_model("Multi-Layer Perceptron", y_test, mlp_pred, mlp_prob),
    ]
    return pd.DataFrame(rows)


def confusion_matrix_table(y_test, rf_pred, mlp_pred):
    rows = []
    for name, pred in [("Random Forest", rf_pred), ("MLP", mlp_pred)]:
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({"Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    return pd.DataFrame(rows)
