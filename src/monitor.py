import os
import argparse
import pandas as pd
import json
import subprocess
from drift import detect_drift

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

def run_monitoring(ref_path, current_path):
    print(f"Monitoring data drift between {ref_path} and {current_path}")
    
    ref_data = pd.read_csv(ref_path)
    curr_data = pd.read_csv(current_path)
    
    # Check if target exists in current data, remove it for drift detection features only
    features_to_check = [c for c in ref_data.columns if c != "target"]
    
    is_drifted, report = detect_drift(ref_data[features_to_check], curr_data[features_to_check])
    
    print("\n--- Drift Report ---")
    print(json.dumps(report, indent=2))
    print("--------------------\n")
    
    if is_drifted:
        print("🚨 DRIFT DETECTED! Triggering auto-retraining...")
        # In a real scenario, this current data might become the new training data or be merged
        # We will retrain on the current_path data for demonstration
        train_script = os.path.join(os.path.dirname(__file__), "train.py")
        subprocess.run(["python", train_script, "--data", current_path])
        print("✅ Retraining completed.")
    else:
        print("✅ No significant drift detected. Model is healthy.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", type=str, default=os.path.join(DATA_DIR, "train.csv"))
    parser.add_argument("--curr", type=str, default=os.path.join(DATA_DIR, "drifted.csv"))
    args = parser.parse_args()
    
    run_monitoring(args.ref, args.curr)
