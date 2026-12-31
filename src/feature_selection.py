"""Seleksi fitur menggunakan Recursive Feature Elimination (RFE)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from sklearn.model_selection import train_test_split

CANDIDATE_K = [6, 8, 10, 12, 14, 16, 20, 24, 28, 34]


def select_feature_count(X_train_processed, y_train, feature_names, tolerance=0.01, random_state=42):
    """Pilih jumlah fitur paling sedikit dengan F1 maksimal-bestF1 <= tolerance."""
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_train_processed, y_train, test_size=0.20,
        random_state=random_state, stratify=y_train
    )
    ranker_estimator = RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=random_state, n_jobs=-1
    )
    ranker = RFE(estimator=ranker_estimator, n_features_to_select=1, step=2)
    ranker.fit(X_fit, y_fit)
    ranked_indices = np.argsort(ranker.ranking_)
    max_features = len(feature_names)
    ks = [k for k in CANDIDATE_K if k <= max_features]
    if max_features not in ks:
        ks.append(max_features)

    rows = []
    for k in ks:
        idx = ranked_indices[:k]
        model = RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=random_state, n_jobs=-1
        )
        model.fit(X_fit[:, idx], y_fit)
        pred = model.predict(X_valid[:, idx])
        proba = model.predict_proba(X_valid[:, idx])[:, 1]
        rows.append({
            "Jumlah Fitur": k,
            "Precision": precision_score(y_valid, pred, zero_division=0),
            "Recall": recall_score(y_valid, pred, zero_division=0),
            "F1-Score": f1_score(y_valid, pred, zero_division=0),
            "Average Precision": average_precision_score(y_valid, proba),
        })
    results = pd.DataFrame(rows).sort_values(
        ["F1-Score", "Average Precision", "Jumlah Fitur"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
    best_f1 = results["F1-Score"].max()
    eligible = results[results["F1-Score"] >= best_f1 - tolerance]
    best_k = int(eligible["Jumlah Fitur"].min())

    final_rfe = RFE(
        estimator=ranker_estimator,
        n_features_to_select=best_k,
        step=2
    )
    final_rfe.fit(X_train_processed, y_train)
    selected_names = np.asarray(feature_names)[final_rfe.support_]
    return final_rfe, selected_names, results, ranker
