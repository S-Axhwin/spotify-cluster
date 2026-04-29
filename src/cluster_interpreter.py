from data_processing import load_and_clean
import numpy as np
import json
import os
import pandas as pd

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
OUT_PATH = os.path.join(BASE_DIR, "models/cluster_names.json")

FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo"
]


def profile_clusters(df, labels):
    df = df.copy()
    df["cluster"] = labels
    return df.groupby("cluster")[FEATURES].mean()


def dominant_features(row):
    sorted_feats = row.sort_values(ascending=False)
    return list(sorted_feats.index[:3])


def name_cluster(row):
    top = dominant_features(row)

    energy = row["energy"]
    valence = row["valence"]
    acoustic = row["acousticness"]
    speech = row["speechiness"]
    instrumental = row["instrumentalness"]

    if instrumental > 0.6:
        return "Instrumental / Focus"
    if acoustic > 0.6:
        return "Acoustic / Calm"
    if energy > 0.7 and valence > 0.6:
        return "Happy / Party"
    if energy < 0.35 and valence < 0.4:
        return "Sad / Chill"
    if speech > 0.5:
        return "Rap / Vocal Heavy"
    if energy > 0.7:
        return "Workout / High Energy"

    return f"Mixed ({top[0]} + {top[1]})"


def run(df, labels):
    profile = profile_clusters(df, labels)

    names = {}

    for c in profile.index:
        names[str(c)] = name_cluster(profile.loc[c])

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    with open(OUT_PATH, "w") as f:
        json.dump(names, f, indent=2)

    print("INFO | Cluster naming completed")
    return names

if __name__ == "__main__":

    import numpy as np

    BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
    DATA_PATH = os.path.join(BASE_DIR, "data/spotify-tracks-dataset.csv")
    LABELS_PATH = os.path.join(BASE_DIR, "models/labels.npy")

    print("INFO | Loading dataset...")
    df = load_and_clean(DATA_PATH)

    print("INFO | Loading cluster labels...")
    labels = np.load(LABELS_PATH)

    print(f"INFO | DF shape: {df.shape}")
    print(f"INFO | Labels shape: {labels.shape}")

    if len(df) != len(labels):
        raise ValueError(
            f"Mismatch: df={len(df)} labels={len(labels)} "
            "→ You are using wrong pipeline or shuffled data"
        )

    print("INFO | Generating cluster names...")

    names = run(df, labels)

    print("INFO | Done. Sample output:")
    print(list(names.items())[:5])