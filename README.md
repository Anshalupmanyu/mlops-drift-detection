# MLOps Pipeline with Drift Detection

An end-to-end Machine Learning Operations (MLOps) project that automatically detects when live data behavior changes (drifts) and instantly re-trains the model to adapt to the real world. 

## What This Project Does
Machine learning models degrade over time because the real world changes. If you train a model to predict user behavior today, it might fail entirely next year. 

This pipeline automatically handles that reality by:
1. Serving a live Random Forest classification model via FastAPI.
2. Continually monitoring incoming feature data using statistical math (Kolmogorov-Smirnov Test and Population Stability Index).
3. Detecting if the input data fundamentally shifts away from the original training distributions.
4. Auto-triggering a retraining pipeline on the new "drifted" data to build a smarter, updated model.
5. Serving a beautiful Interactive Dashboard to test the model and watch the drift engine live!

## Tech Stack
- **Python** (Core logic and math)
- **FastAPI** (REST endpoints for inference and dashboard serving)
- **Scikit-learn** (Random Forest Modeling)
- **SciPy & Pandas** (Data manipulation and Statistical tests like KS-Test)
- **Docker** (For completely isolated environment execution)

## Local Setup Instructions

1. Ensure you have Conda installed. 
2. Clone the repository and navigate inside it.
3. Install the environment to get all the required packages:
```bash
conda env create -f environment.yml
conda activate mlops-drift-detection
```

## Running the Pipeline

### Generating the initial scenario
In a real production environment, this would be your corporate database. For testing this pipeline, we will generate thousands of rows of synthetic data containing a "base" state and an artificially shifted "drift" state.
```bash
python src/data_generator.py
```

### Train the Initial Model
This will learn the base scenario and save the model file to the local disk:
```bash
python src/train.py
```

### Start the Engine
Start up the live inference application and the dashboard:
```bash
uvicorn src.serve:app --reload
```

You can now open your browser to `http://localhost:8000`. You can punch in feature numbers to test the classification natively. Click "Run Monitor" in your dashboard to officially test the drift logic. It will detect the shifted data we generated, alert you on screen, and retrain the model in the background immediately!

## Docker setup
If you don't want to deal with Conda locally, you can spin up the entire pre-configured ecosystem doing:
```bash
docker-compose up --build -d
```
The Docker orchestration automatically runs the data generation, training, and hosts the API all at once.
