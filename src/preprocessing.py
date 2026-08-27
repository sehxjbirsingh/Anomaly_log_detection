"""
preprocessing.py
-----------------
Turns raw system log rows into a numeric feature matrix suitable for
unsupervised learning. No label information is used in feature construction
(labels are only used later, for evaluation).

Feature engineering strategy:
  1. Temporal features    -> hour of day, is_offhours, is_weekend
  2. Behavioral features  -> response_time_ms, bytes_sent, failed_login_streak
  3. Categorical encodings-> one-hot for service, log_level; status class (2xx/4xx/5xx)
  4. Frequency features   -> rolling request count per user in a trailing window
     (helps flag brute-force / burst behavior without using explicit labels)

All numeric features are standardized (zero mean, unit variance) since
distance-based models (DBSCAN, LOF) and Isolation Forest thresholds are
sensitive to feature scale.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def load_logs(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def _status_class(code: int) -> str:
    if 200 <= code < 300:
        return "2xx"
    if 300 <= code < 400:
        return "3xx"
    if 400 <= code < 500:
        return "4xx"
    return "5xx"


def engineer_features(df: pd.DataFrame, window_minutes: int = 10) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True)

    # --- Temporal features ---
    df["hour"] = df["timestamp"].dt.hour
    df["is_offhours"] = df["hour"].apply(lambda h: 1 if h < 6 else 0)
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    # --- Status class ---
    df["status_class"] = df["status_code"].apply(_status_class)

    # --- Rolling request frequency per user (burst/brute-force signal) ---
    df = df.set_index("timestamp")
    freq = (
        df.groupby("user")["user"]
        .rolling(f"{window_minutes}min").count()
        .rename("user_request_freq")
    )
    freq.index = freq.index.get_level_values(1)
    df = df.reset_index()
    df["user_request_freq"] = freq.values

    return df


def build_feature_matrix(df: pd.DataFrame):
    """Returns (feature_dataframe, scaled_numpy_matrix, scaler, feature_names)."""

    categorical_cols = ["service", "log_level", "status_class"]
    numeric_cols = ["response_time_ms", "bytes_sent", "failed_login_streak",
                     "hour", "is_offhours", "is_weekend", "user_request_freq"]

    cat_encoded = pd.get_dummies(df[categorical_cols], prefix=categorical_cols)
    feature_df = pd.concat([df[numeric_cols].reset_index(drop=True),
                             cat_encoded.reset_index(drop=True)], axis=1)
    feature_df = feature_df.fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_df.values)

    return feature_df, X_scaled, scaler, list(feature_df.columns)


if __name__ == "__main__":
    df = load_logs("/home/claude/anomaly_log_detection/data/system_logs.csv")
    df = engineer_features(df)
    feature_df, X_scaled, scaler, names = build_feature_matrix(df)
    print("Feature matrix shape:", X_scaled.shape)
    print("Feature names:", names)
