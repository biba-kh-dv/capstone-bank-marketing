"""Pemuatan data, feature engineering, split, dan preprocessing."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

EXCLUDED_FEATURES = ["duration", "campaign", "contact", "day", "month"]
TARGET_COLUMN = "y"
NUMERIC_BASE = ["age", "balance", "pdays", "previous"]


def load_bank_data(csv_path: str | Path) -> pd.DataFrame:
    """Membaca bank-full.csv UCI yang menggunakan pemisah titik koma."""
    return pd.read_csv(csv_path, sep=";")


def make_features(df: pd.DataFrame):
    """Menghasilkan X dan y dengan 11 fitur awal + indikator pdays."""
    required = [c for c in df.columns if c not in EXCLUDED_FEATURES + [TARGET_COLUMN]]
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COLUMN}' tidak ditemukan.")
    X = df[required].copy()
    if "pdays" not in X.columns:
        raise ValueError("Kolom 'pdays' tidak tersedia.")
    never_contacted = X["pdays"].eq(-1)
    X["never_contacted_before"] = never_contacted.astype(int)
    X.loc[never_contacted, "pdays"] = float("nan")
    y = df[TARGET_COLUMN].map({"no": 0, "yes": 1})
    if y.isna().any():
        raise ValueError("Target memiliki nilai selain 'no' atau 'yes'.")
    return X, y.astype(int)


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Membuat transformer; parameter hanya dipelajari saat fit pada train."""
    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # kompatibilitas scikit-learn versi lama
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", encoder),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ], remainder="drop")


def split_and_preprocess(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    """Split stratified sebelum fit preprocessing untuk mencegah leakage."""
    X, y = make_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    preprocessor = build_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "feature_names": feature_names,
        "candidate_features": X.columns.tolist(),
    }
