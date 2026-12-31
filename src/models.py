"""Oversampling dan konfigurasi model Random Forest serta MLP."""
import pandas as pd
from sklearn.utils import resample
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


def random_oversample(X, y, random_state=42):
    """Oversample kelas minoritas pada data training saja."""
    frame = pd.DataFrame(X).copy()
    frame["target"] = pd.Series(y).reset_index(drop=True).to_numpy()
    counts = frame["target"].value_counts()
    majority_label = counts.idxmax()
    minority_label = counts.idxmin()
    majority = frame[frame.target == majority_label]
    minority = frame[frame.target == minority_label]
    minority_up = resample(
        minority, replace=True, n_samples=len(majority), random_state=random_state
    )
    balanced = pd.concat([majority, minority_up]).sample(frac=1, random_state=random_state)
    y_balanced = balanced.pop("target").to_numpy()
    return balanced.to_numpy(), y_balanced


def build_random_forest(random_state=42):
    return RandomForestClassifier(
        n_estimators=300, max_features="sqrt", max_depth=None,
        min_samples_split=5, min_samples_leaf=2,
        random_state=random_state, n_jobs=-1
    )


def build_mlp(random_state=42):
    return MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
        alpha=0.0001, batch_size=256, learning_rate_init=0.001,
        max_iter=300, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=15, random_state=random_state, verbose=False
    )
