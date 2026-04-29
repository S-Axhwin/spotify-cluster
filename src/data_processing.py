import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")


FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
    "loudness"
]


def load_and_clean(path):
    df = pd.read_csv(path)

    print("Raw shape:", df.shape)

    # remove junk
    df = df.drop(columns=[c for c in ["Unnamed: 0", "Unnamed: 0.1"] if c in df.columns])

    df = df.drop_duplicates()

    # clip extreme values
    if "loudness" in df:
        df["loudness"] = np.clip(df["loudness"], -60, 0)

    if "time_signature" in df:
        df["time_signature"] = np.clip(df["time_signature"], 0, 5)

    print("Clean shape:", df.shape)

    return df


# -----------------------------
# FIXED FEATURE MATRIX
# -----------------------------
def get_feature_matrix(df):
    return df[FEATURES].copy()


# -----------------------------
# CRITICAL FIX: balanced scaling
# -----------------------------
def scale_features(X):

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 🔥 FIX TEMPO + LOUDNESS DOMINANCE
    weights = np.array([
        1.0,  # danceability
        1.1,  # energy
        1.0,  # valence
        1.0,  # acousticness
        0.9,  # instrumentalness
        1.0,  # speechiness
        0.6,  # tempo ↓ IMPORTANT FIX
        0.7   # loudness ↓ IMPORTANT FIX
    ])

    X_scaled = X_scaled * weights

    return X_scaled, scaler