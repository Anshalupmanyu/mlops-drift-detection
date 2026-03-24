import numpy as np
from scipy.stats import ks_2samp

def calculate_psi(expected, actual, buckets=10):
    """Calculate the Population Stability Index (PSI) for two distributions."""
    def scale_range(input, min, max):
        input += -(np.min(input))
        input /= np.max(input) / (max - min)
        input += min
        return input

    breakpoints = np.arange(0, buckets + 1) / (buckets) * 100
    breakpoints = scale_range(breakpoints, np.min(expected), np.max(expected))
    
    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)
    
    # Replace 0s with a small value to avoid division by zero
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
    
    psi_value = np.sum((actual_percents - expected_percents) * np.log(actual_percents / expected_percents))
    return float(psi_value)

def detect_drift(ref_data, curr_data, p_val_threshold=0.05, psi_threshold=0.1):
    """
    Detects data drift using KS-Test and PSI.
    Returns a dictionary of drift results for each feature.
    """
    drift_report = {}
    is_drifted = False
    
    for col in ref_data.columns:
        if col == "target":
            continue
            
        ref_col = ref_data[col].dropna().values
        curr_col = curr_data[col].dropna().values
        
        # KS Test
        statistic, p_value = ks_2samp(ref_col, curr_col)
        
        # PSI
        psi = calculate_psi(ref_col, curr_col)
        
        feature_drifted = bool((p_value < p_val_threshold) or (psi > psi_threshold))
        if feature_drifted:
            is_drifted = True
            
        drift_report[col] = {
            "p_value": float(p_value),
            "psi": float(psi),
            "drift_detected": feature_drifted
        }
        
    return is_drifted, drift_report

if __name__ == "__main__":
    # Simple test
    import pandas as pd
    ref = pd.DataFrame({"f1": np.random.normal(0, 1, 1000)})
    curr = pd.DataFrame({"f1": np.random.normal(0.5, 1, 1000)})
    drift, report = detect_drift(ref, curr)
    print(f"Drift detected: {drift}")
    print(report)
