# app.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd

MODEL_PATH = 'best_rf_pipeline.joblib'
app = Flask(__name__)
model = joblib.load(MODEL_PATH)

@app.route('/health')
def health():
    return jsonify({'status':'ok'})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    # Expect either a dict with single patient or a list of dicts
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, list):
        df = pd.DataFrame(data)
    else:
        return jsonify({'error':'Invalid input format, send JSON dict or list of dicts'}), 400

    # Basic safety: ensure columns exist — if missing columns, fill with NaN
    # Extract expected columns from the model pipeline preprocessor
    try:
        expected_cols = model.named_steps['preprocessor'].transformers[0][2]
    except Exception:
        expected_cols = df.columns.tolist()

    for c in expected_cols:
        if c not in df.columns:
            df[c] = None

    proba = model.predict_proba(df)[:,1]
    pred = model.predict(df)

    results = []
    for p, pr in zip(pred, proba):
        results.append({'prediction': int(p), 'probability': float(pr)})

    return jsonify({'results': results})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
