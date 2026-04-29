import numpy as np
from sklearn.preprocessing import StandardScaler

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

def fit_scaler(X):
    print("INFO | Fitting StandardScaler (fixing tempo scale issue)")
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


def scale_features(X, scaler):
    print("INFO | Scaling features (tempo normalized properly now)")
    return scaler.transform(X)