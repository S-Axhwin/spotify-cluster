import os
import numpy as np

from data_processing import load_and_clean, get_feature_matrix
from feature_engineering import fit_scaler, scale_features

from model_training_hdbscan import run_pipeline
from cluster_interpreter import run as generate_cluster_names
from visual import run_visualization


BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data/spotify-tracks-dataset.csv")


def log(msg):
    print(f"INFO | {msg}")


def main():

    log("========== SPOTIFY ML PIPELINE START ==========")

    # ─────────────────────────────────────────────
    # 1. LOAD DATA
    # ─────────────────────────────────────────────
    log("Loading dataset...")
    df = load_and_clean(DATA_PATH)

    X_raw = get_feature_matrix(df)

    log(f"Dataset shape: {df.shape}")

    # ─────────────────────────────────────────────
    # 2. SCALING
    # ─────────────────────────────────────────────
    log("Fitting scaler...")
    scaler = fit_scaler(X_raw)

    X_scaled = scale_features(X_raw, scaler)

    log("Scaling complete")

    # ─────────────────────────────────────────────
    # 3. MODEL TRAINING (IMPORTANT FIX)
    # ─────────────────────────────────────────────
    log("Training HDBSCAN pipeline...")

    # ✅ FIX: pass BOTH X and df
    model, labels, X_umap, df_sample = run_pipeline(X_scaled, df)

    unique, counts = np.unique(labels, return_counts=True)

    log("Cluster distribution:")
    for c, n in zip(unique, counts):
        log(f"Cluster {c}: {n}")

    # ─────────────────────────────────────────────
    # 4. CLUSTER NAMING (use SAME df_sample!)
    # ─────────────────────────────────────────────
    log("Generating cluster names...")

    cluster_names = generate_cluster_names(df_sample, labels)

    log(f"Generated {len(cluster_names)} cluster names")

    # ─────────────────────────────────────────────
    # 5. VISUALIZATION (USE MODEL SPACE, NOT RAW X)
    # ─────────────────────────────────────────────
    log("Generating visualizations...")

    run_visualization(X_umap, df_sample, labels)

    # ─────────────────────────────────────────────
    log("========== PIPELINE COMPLETE ==========")


if __name__ == "__main__":
    main()