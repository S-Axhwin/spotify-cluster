import os
import json
import numpy as np
import pandas as pd

import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
from sklearn.cluster import KMeans


BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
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
# PIPELINE
# ─────────────────────────────────────────────

def process(X, df):
    print("INFO | Scaling...")
    X = StandardScaler().fit_transform(X)

    print("INFO | PCA...")
    X = PCA(n_components=10, random_state=42).fit_transform(X)

    print("INFO | UMAP (fast)...")
    X_2d = umap.UMAP(
        n_components=3,
        n_neighbors=25,
        min_dist=0.2,
        n_jobs=-1,
        random_state=42
    ).fit_transform(X)

    print("INFO | KMeans clustering...")
    kmeans = KMeans(n_clusters=6, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(X)

    return X_2d, labels, df


# ─────────────────────────────────────────────
# 3D VISUAL
# ─────────────────────────────────────────────

def plot_3d(X_3d, labels):
    df = pd.DataFrame(X_3d, columns=["x", "y", "z"])
    df["cluster"] = labels.astype(str)

    fig = px.scatter_3d(
        df,
        x="x",
        y="y",
        z="z",
        color="cluster",
        title="Spotify Music Clusters (Clean 3D View)",
        opacity=0.7
    )

    path = os.path.join(OUT_DIR, "clusters_3d.html")
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.write_html(path)

    print("INFO | 3D saved →", path)
    fig.show()


# ─────────────────────────────────────────────
# RADAR
# ─────────────────────────────────────────────

def plot_radar(df, labels):
    df = df.copy()
    df["cluster"] = labels

    scaler = StandardScaler()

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
            name=f"Cluster {c}"
        ))

    fig.update_layout(
        title="Music Cluster Profiles (Radar View)",
        polar=dict(radialaxis=dict(visible=True))
    )

    path = os.path.join(OUT_DIR, "clusters_radar.html")
    fig.write_html(path)

    print("INFO | Radar saved →", path)
    fig.show()


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────

def run(X, df):
    X_3d, labels, df = process(X, df)

    plot_3d(X_3d, labels)
    plot_radar(df, labels)
if __name__ == "__main__":

    import os
    from data_processing import load_and_clean, get_feature_matrix

    BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
    DATA_PATH = os.path.join(BASE_DIR, "data/spotify-tracks-dataset.csv")

    print("INFO | Loading dataset...")

    df = load_and_clean(DATA_PATH)
    X = get_feature_matrix(df)

    print(f"INFO | Data loaded: {df.shape}")

    run(X, df)