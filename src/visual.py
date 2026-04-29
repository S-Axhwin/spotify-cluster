import os
import numpy as np
import pandas as pd
import joblib
import json

import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")

LABELS_PATH = os.path.join(BASE_DIR, "models/labels.npy")
MODEL_PATH = os.path.join(BASE_DIR, "models/hdbscan.joblib")
NAMES_PATH = os.path.join(BASE_DIR, "models/cluster_names.json")
OUT_DIR = os.path.join(BASE_DIR, "app/templates")


FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo"
]


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────

def load():
    labels = np.load(LABELS_PATH)

    names = {}
    if os.path.exists(NAMES_PATH):
        with open(NAMES_PATH, "r") as f:
            names = json.load(f)

    return labels, names


# ─────────────────────────────────────────────
# 3D VISUAL
# ─────────────────────────────────────────────

def plot_3d(X, labels, names):
    df = pd.DataFrame(X[:, :3], columns=["x", "y", "z"])
    df["cluster"] = labels.astype(str)
    df["name"] = df["cluster"].map(names)

    fig = px.scatter_3d(
        df,
        x="x",
        y="y",
        z="z",
        color="name",
        title="Spotify Clusters (HDBSCAN - 3D Space)"
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "clusters_3d.html")
    fig.write_html(path)

    print("INFO | 3D saved →", path)
    fig.show()


# ─────────────────────────────────────────────
# RADAR
# ─────────────────────────────────────────────

def plot_radar(df, labels, names):
    df = df.copy()
    df["cluster"] = labels

    scaler = MinMaxScaler()
    grouped = df.groupby("cluster")[FEATURES].mean()
    scaled = scaler.fit_transform(grouped)

    fig = go.Figure()

    for i, c in enumerate(grouped.index):
        values = scaled[i].tolist()
        values += values[:1]

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=FEATURES + [FEATURES[0]],
            fill="toself",
            name=names.get(str(c), f"Cluster {c}")
        ))

    fig.update_layout(
        title="Cluster Personality Radar",
        polar=dict(radialaxis=dict(visible=True))
    )

    path = os.path.join(OUT_DIR, "clusters_radar.html")
    fig.write_html(path)

    print("INFO | Radar saved →", path)
    fig.show()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_visualization(X, df, labels):
    labels, names = load()

    print("INFO | Running visualization...")

    plot_3d(X, labels, names)
    plot_radar(df, labels, names)


if __name__ == "__main__":

    import sys
    sys.path.append(os.path.dirname(__file__))

    from data_processing import load_and_clean, get_feature_matrix
    from feature_engineering import fit_scaler, scale_features

    print("INFO | Loading dataset...")

    BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
    DATA_PATH = os.path.join(BASE_DIR, "data/spotify-tracks-dataset.csv")

    df = load_and_clean(DATA_PATH)

    print("INFO | Loading features...")

    X_raw = get_feature_matrix(df)

    print("INFO | Loading scaler...")

    # IMPORTANT: reuse SAME scaler used during training
    scaler = joblib.load(os.path.join(BASE_DIR, "models/scaler.joblib"))
    X_scaled = scale_features(X_raw, scaler)

    print("INFO | Loading labels...")

    labels = np.load(os.path.join(BASE_DIR, "models/labels.npy"))

    print(f"INFO | Shapes → X: {X_scaled.shape}, df: {df.shape}, labels: {labels.shape}")

    if len(df) != len(labels):
        raise ValueError(
            "Mismatch between dataset and labels. "
            "You likely shuffled data after training."
        )

    print("INFO | Running visualization pipeline...")

    run_visualization(X_scaled, df, labels)

    print("INFO | Visualization complete.")