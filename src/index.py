import logging

if __name__ == "__main__":
    logger = logging.getLogger(__name__)
    logger.info("Starting training pipeline...")

    from data_processing import load_and_clean, get_feature_matrix
    from feature_engineering import fit_scaler, scale_features
    from model_training_hdbscan import run_pipeline

    import os

    BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
    path = os.path.join(BASE_DIR, "data/spotify-tracks-dataset.csv")

    logger.info("Loading dataset...")
    df = load_and_clean(path)

    X = get_feature_matrix(df)

    scaler = fit_scaler(X)
    X_scaled = scale_features(X, scaler)

    logger.info("Training model...")
    model, labels, pca = run_pipeline(X_scaled)

    logger.info("DONE TRAINING")

    import numpy as np
    unique, counts = np.unique(labels, return_counts=True)

    logger.info("Cluster distribution:")
    for c, n in zip(unique, counts):
        logger.info(f"Cluster {c}: {n}")