# Diabetes Prediction Project (PIMA Indians Dataset)

This repository contains a full pipeline for training, evaluating, and deploying a diabetes prediction model using the PIMA Indians Diabetes dataset.

Files included:
- `diabetes_notebook.py` - Step-by-step notebook-style script from data loading to model saving and evaluation.
- `streamlit_app.py` - Interactive Streamlit app for single-patient inference (requires `best_rf_pipeline.joblib` in same folder).
- `app.py` - Minimal Flask REST API exposing `/predict` and `/health` endpoints (requires `best_rf_pipeline.joblib`).
- `requirements.txt` - Python package requirements to run the notebook, Streamlit app, and Flask app.
- `Dockerfile` - Simple Dockerfile to containerize the Flask API.
- `best_rf_pipeline.joblib` - **NOT** included. After running the notebook and training, `best_rf_pipeline.joblib` will be saved in working dir; place it alongside the apps for them to work.
- `diabetes.csv` - **NOT** included. You must download the PIMA dataset (commonly named `diabetes.csv`) and place it in the same directory before running the notebook.

## Quick start (local)

1. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # on Windows: venv\Scripts\activate
   ```

2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

3. Place `diabetes.csv` in the project folder. The notebook expects columns:
   `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`.

4. Run training (Jupyter or run the script):
   ```bash
   python diabetes_notebook.py
   ```
   This will train and save `best_rf_pipeline.joblib` to the working directory.

5. Run Streamlit demo:
   ```bash
   streamlit run streamlit_app.py
   ```
   Make sure `best_rf_pipeline.joblib` is present.

6. Run Flask API:
   ```bash
   python app.py
   ```
   Or build Docker image:
   ```bash
   docker build -t diabetes-api .
   docker run -p 5000:5000 diabetes-api
   ```

## API examples

Predict (single patient):
```bash
curl -X POST -H "Content-Type: application/json" -d '{
  "Pregnancies": 2,
  "Glucose": 120,
  "BloodPressure": 70,
  "SkinThickness": 20,
  "Insulin": 79,
  "BMI": 28.1,
  "DiabetesPedigreeFunction": 0.5,
  "Age": 29
}' http://localhost:5000/predict
```

## Notes & next steps
- This code is educational. For any clinical use, obtain necessary approvals and validate on diverse, external datasets.
- Consider adding SHAP explanations for model interpretability in the Streamlit app.
- For production APIs, use a WSGI server (gunicorn) and enable HTTPS / authentication.

