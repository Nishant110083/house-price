"""
Offline training script — run once, produces model/model.pkl.
Never executed inside the Docker serving image.
"""

import json
import logging
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, ShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "Bengaluru_House_Data.csv")
OUT_PATH  = os.path.join(BASE_DIR, "model", "model.pkl")
META_PATH = os.path.join(BASE_DIR, "model", "model_meta.json")


def convert_sqft(x):
    tokens = str(x).split("-")
    if len(tokens) == 2:
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2
        except ValueError:
            return None
    try:
        return float(x)
    except ValueError:
        return None


def clean(df):
    df = df.dropna(subset=["size", "total_sqft", "bath", "price", "location"]).copy()
    df["balcony"] = df["balcony"].fillna(0).astype(float)
    df["bhk"] = df["size"].apply(lambda x: int(x.split()[0]))
    df["total_sqft"] = df["total_sqft"].apply(convert_sqft)
    df = df.dropna(subset=["total_sqft"])
    df = df[df["total_sqft"] / df["bhk"] >= 300].copy()
    df["location"] = df["location"].str.strip()
    loc_counts = df["location"].value_counts()
    df["location"] = df["location"].apply(
        lambda x: "other" if loc_counts[x] <= 10 else x
    )
    df["price_per_sqft"] = df["price"] * 1e5 / df["total_sqft"]
    # Remove outliers per location using boolean mask (avoids groupby column loss)
    keep = pd.Series(True, index=df.index)
    for loc, grp in df.groupby("location"):
        m, s = grp["price_per_sqft"].mean(), grp["price_per_sqft"].std()
        bad = grp[(grp["price_per_sqft"] < m - s) | (grp["price_per_sqft"] > m + s)].index
        keep[bad] = False
    df = df[keep].reset_index(drop=True)
    return df.drop(columns=["price_per_sqft"])


def build_features(df):
    dummies = pd.get_dummies(df["location"], drop_first=False)
    features = pd.concat([df[["total_sqft", "bath", "balcony", "bhk"]], dummies], axis=1)
    features.columns = features.columns.str.lower().str.strip()
    return features.values, df["price"].values, features.columns.tolist()


def train():
    log.info("Loading data from %s", DATA_PATH)
    raw = pd.read_csv(DATA_PATH)
    log.info("Raw rows: %d", len(raw))

    df = clean(raw)
    log.info("Clean rows: %d", len(df))

    X, y, cols = build_features(df)
    log.info("Feature count: %d", len(cols))

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso()),
    ])
    param_grid = {"model__alpha": [0.1, 1, 2, 5, 10]}
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    gs = GridSearchCV(pipeline, param_grid, cv=cv, scoring="r2", n_jobs=-1)
    gs.fit(X, y)

    best = gs.best_estimator_
    best_alpha = gs.best_params_["model__alpha"]
    log.info("Best alpha: %s", best_alpha)

    scores = cross_val_score(best, X, y, cv=cv, scoring="r2")
    r2_mean = float(scores.mean())
    r2_std  = float(scores.std())
    log.info("CV R² = %.4f ± %.4f", r2_mean, r2_std)

    artifact = {"model": best, "data_columns": cols}
    joblib.dump(artifact, OUT_PATH)
    log.info("Model saved → %s", OUT_PATH)

    meta = {
        "best_alpha": best_alpha,
        "cv_r2_mean": round(r2_mean, 4),
        "cv_r2_std":  round(r2_std, 4),
        "n_features":   len(cols),
        "n_train_rows": len(df),
        "locations": sorted(df["location"].unique().tolist()),
        "bhk_values": sorted(df["bhk"].unique().tolist()),
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Metadata saved → %s", META_PATH)
    log.info("Training complete.")


if __name__ == "__main__":
    train()
