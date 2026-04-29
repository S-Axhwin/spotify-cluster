import os
import numpy as np
import pandas as pd

from dash import Dash, dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go

import umap.umap_ as umap

from data_processing import load_and_clean
from model_training import load_labels


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data/spotify-tracks-dataset.csv")
LABELS_PATH = os.path.join(BASE_DIR, "models/cluster_labels.npy")

FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo"
]


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

print("Loading dataset...")

df = load_and_clean(DATA_PATH)

labels = np.load(LABELS_PATH)

df = df.reset_index(drop=True)
df["cluster"] = labels


# 🔥 SPEED OPTIMIZATION (VERY IMPORTANT)
# sample for UMAP so it doesn’t die

SAMPLE_SIZE = 15000
df_sample = df.sample(min(SAMPLE_SIZE, len(df)), random_state=42)


# ─────────────────────────────────────────────
# UMAP 3D EMBEDDING
# ─────────────────────────────────────────────

print("Running UMAP (this may take a bit)...")

reducer = umap.UMAP(
    n_components=3,
    n_neighbors=30,
    min_dist=0.1,
    random_state=42
)

embedding = reducer.fit_transform(df_sample[FEATURES])

df_sample["x"] = embedding[:, 0]
df_sample["y"] = embedding[:, 1]
df_sample["z"] = embedding[:, 2]


# ─────────────────────────────────────────────
# RADAR FUNCTION
# ─────────────────────────────────────────────

def get_radar(cluster_id):
    cluster_df = df[df["cluster"] == cluster_id][FEATURES].mean()

    vals = (cluster_df - df[FEATURES].min()) / (df[FEATURES].max() - df[FEATURES].min() + 1e-9)

    vals = vals.tolist()
    vals += vals[:1]

    return vals


# ─────────────────────────────────────────────
# DASH APP
# ─────────────────────────────────────────────

app = Dash(__name__)


app.layout = html.Div([
    html.H1("🎧 Spotify ML Cluster Dashboard", style={"textAlign": "center"}),

    html.Div([
        html.Label("Select Cluster"),
        dcc.Dropdown(
            id="cluster-dropdown",
            options=[{"label": f"Cluster {i}", "value": i} for i in sorted(df["cluster"].unique())],
            value=0
        )
    ], style={"width": "30%", "margin": "auto"}),

    html.Div([
        dcc.Graph(id="3d-graph")
    ]),

    html.Div([
        dcc.Graph(id="radar-chart")
    ])
])


# ─────────────────────────────────────────────
# 3D GRAPH
# ─────────────────────────────────────────────

@app.callback(
    Output("3d-graph", "figure"),
    Input("cluster-dropdown", "value")
)
def update_3d(selected_cluster):

    filtered = df_sample[df_sample["cluster"] == selected_cluster]

    fig = px.scatter_3d(
        df_sample,
        x="x",
        y="y",
        z="z",
        color="cluster",
        opacity=0.4,
        hover_data=["track_name", "artists", "cluster"]
    )

    # highlight selected cluster
    fig.add_trace(
        px.scatter_3d(
            filtered,
            x="x",
            y="y",
            z="z",
            color_discrete_sequence=["red"]
        ).data[0]
    )

    fig.update_layout(
        title="3D UMAP Music Space",
        height=700
    )

    return fig


# ─────────────────────────────────────────────
# RADAR GRAPH
# ─────────────────────────────────────────────

@app.callback(
    Output("radar-chart", "figure"),
    Input("cluster-dropdown", "value")
)
def update_radar(cluster_id):

    values = get_radar(cluster_id)

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=FEATURES + [FEATURES[0]],
        fill="toself",
        name=f"Cluster {cluster_id}"
    ))

    fig.update_layout(
        title=f"Cluster {cluster_id} Audio Profile",
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False
    )

    return fig


# ─────────────────────────────────────────────
# RUN SERVER
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True)