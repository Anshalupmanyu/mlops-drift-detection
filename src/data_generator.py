import os
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

def generate_datasets():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print("Generating synthetic dataset...")
    # Base dataset
    X, y = make_classification(n_samples=2000, n_features=5, n_informative=3, n_redundant=0, 
                               random_state=42, class_sep=1.5)
    
    feature_names = [f"feature_{i}" for i in range(5)]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    
    # Train dataset (1000 samples)
    train_df = df.iloc[:1000].copy()
    train_df.to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
    
    # Current dataset - same distribution (500 samples)
    current_df = df.iloc[1000:1500].copy()
    current_df.to_csv(os.path.join(DATA_DIR, "current.csv"), index=False)
    
    # Drift dataset - shift means and add noise (500 samples)
    drift_df = df.iloc[1500:].copy()
    # Introduce drift into feature_0 and feature_1
    drift_df["feature_0"] = drift_df["feature_0"] + 2.5
    drift_df["feature_1"] = drift_df["feature_1"] * 1.5 + 1.0
    drift_df.to_csv(os.path.join(DATA_DIR, "drifted.csv"), index=False)
    
    print(f"Datasets generated in {DATA_DIR}")

if __name__ == "__main__":
    generate_datasets()
