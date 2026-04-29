import os
import json
import numpy as np
import joblib
import logging

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan

logging.basicConfig(level=logging.INFO, format="INFO | %(message)s")

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "hdbscan.joblib")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.npy")
UMAP_PATH = os.path.join(MODELS_DIR, "umap.npy")
PCA_PATH = os.path.join(MODELS_DIR, "pca.joblib")
META_PATH = os.path.join(MODELS_DIR, "meta.json")


# ─────────────────────────────────────────────
# PCA
# ─────────────────────────────────────────────

def apply_pca(X, n_components=10):
    logging.info(f"Applying PCA → {n_components} components")

    n_components = min(n_components, X.shape[1])

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)

    logging.info(f"PCA variance → {sum(pca.explained_variance_ratio_):.4f}")
    return X_pca, pca


# ─────────────────────────────────────────────
# UMAP (FAST + PARALLEL)
# ─────────────────────────────────────────────

def apply_umap(X):
    logging.info("Running UMAP (fast + parallel)...")

    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=20,
        min_dist=0.1,
        metric="euclidean",
        n_jobs=-1,          # 🔥 PARALLELISM FIX
        random_state=42
    )

    X_umap = reducer.fit_transform(X)
    return X_umap


# ─────────────────────────────────────────────
# HDBSCAN
# ─────────────────────────────────────────────

def train_hdbscan(X):
    logging.info("Training HDBSCAN model...")

    model = hdbscan.HDBSCAN(
        min_cluster_size=800,   # important tuning (controls cluster count)
        min_samples=20,         # reduces -1 noise explosion
        metric="euclidean",
        cluster_selection_method="eom"
    )

    labels = model.fit_predict(X)

    clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise = np.sum(labels == -1)

    logging.info(f"Clusters found → {clusters}")
    logging.info(f"Noise points (-1) → {noise}")

    return model, labels


# ─────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(X_scaled, df=None):
    """
    FIXED VERSION:
    - takes only X_scaled (no df dependency)
    - returns everything needed for visualization
    """

    os.makedirs(MODELS_DIR, exist_ok=True)

    # STEP 1: PCA
    X_pca, pca = apply_pca(X_scaled, n_components=10)

    # STEP 2: UMAP
    X_umap = apply_umap(X_pca)

    # STEP 3: HDBSCAN
    model, labels = train_hdbscan(X_umap)

    # STEP 4: SAVE
    joblib.dump(model, MODEL_PATH)
    joblib.dump(pca, PCA_PATH)
    np.save(LABELS_PATH, labels)
    np.save(UMAP_PATH, X_umap)

    meta = {
        "n_samples": len(labels),
        "n_clusters": int(len(set(labels)) - (1 if -1 in labels else 0)),
        "noise": int(np.sum(labels == -1))
    }

    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    logging.info("Model saved successfully")

    return model, labels, X_umap, pca