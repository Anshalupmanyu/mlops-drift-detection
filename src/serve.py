import os
import joblib
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import subprocess

app = FastAPI(title="MLOps Prediction & Monitoring Engine")
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_detection_model.pkl")

class Features(BaseModel):
    feature_0: float
    feature_1: float
    feature_2: float
    feature_3: float
    feature_4: float

@app.get("/health")
def health_check():
    if os.path.exists(MODEL_PATH):
        return {"status": "healthy", "model": "loaded"}
    return {"status": "unhealthy", "model": "missing"}

@app.post("/predict")
def predict(features: Features):
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model not found or could not be loaded: {str(e)}")

    data = pd.DataFrame([{
        "feature_0": features.feature_0,
        "feature_1": features.feature_1,
        "feature_2": features.feature_2,
        "feature_3": features.feature_3,
        "feature_4": features.feature_4
    }])
    
    prediction = model.predict(data)
    
    return {"prediction": int(prediction[0]), "status": "success"}

@app.get("/trigger-monitor")
def trigger_monitor():
    try:
        script_path = os.path.join(os.path.dirname(__file__), "monitor.py")
        result = subprocess.run(["python", script_path], capture_output=True, text=True)
        return {"status": "Monitoring Executed", "output": result.stdout}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", response_class=HTMLResponse)
def index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>API is running. UI not found!</h1>"

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
