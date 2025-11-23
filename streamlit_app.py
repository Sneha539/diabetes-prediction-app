# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import datetime

st.set_page_config(page_title='Diabetes Risk Predictor', layout='wide')

st.title('Diabetes Risk Predictor — PIMA dataset model')

MODEL_PATH = 'best_rf_pipeline.joblib'

@st.cache_resource
def load_model(path=MODEL_PATH):
    return joblib.load(path)

# Load model, show helpful error if missing
try:
    model = load_model()
except Exception as e:
    st.error(f'Could not load model at {MODEL_PATH}: {e}')
    st.stop()

# Show expected columns (for debugging)
try:
    expected_cols = list(model.named_steps['preprocessor'].transformers[0][2])
except Exception:
    expected_cols = []

st.sidebar.header('Patient data')
# Create input widgets for features (use typical ranges as placeholders)
Pregnancies = st.sidebar.number_input('Pregnancies', min_value=0, max_value=20, value=1)
Glucose = st.sidebar.number_input('Glucose', min_value=0.0, max_value=300.0, value=120.0)
BloodPressure = st.sidebar.number_input('BloodPressure', min_value=0.0, max_value=200.0, value=70.0)
SkinThickness = st.sidebar.number_input('SkinThickness', min_value=0.0, max_value=100.0, value=20.0)
Insulin = st.sidebar.number_input('Insulin', min_value=0.0, max_value=1000.0, value=79.0)
BMI = st.sidebar.number_input('BMI', min_value=0.0, max_value=70.0, value=28.0)
DiabetesPedigreeFunction = st.sidebar.number_input('DiabetesPedigreeFunction', min_value=0.0, max_value=5.0, value=0.5, format="%.2f")
Age = st.sidebar.number_input('Age', min_value=10, max_value=120, value=29)

st.sidebar.markdown('---')
st.sidebar.subheader('Prediction settings')
threshold = st.sidebar.slider('Decision threshold for positive (diabetic) class', min_value=0.0, max_value=1.0, value=0.5, step=0.01)
log_predictions = st.sidebar.checkbox('Log predictions to CSV', value=True)
enable_shap = st.sidebar.checkbox('Show SHAP explanations (may be slow)', value=False)
st.sidebar.markdown('---')
st.sidebar.write('Model expects (preprocessor) columns:')
st.sidebar.write(expected_cols)

# Build input dataframe
inp = {
    'Pregnancies': Pregnancies,
    'Glucose': Glucose,
    'BloodPressure': BloodPressure,
    'SkinThickness': SkinThickness,
    'Insulin': Insulin,
    'BMI': BMI,
    'DiabetesPedigreeFunction': DiabetesPedigreeFunction,
    'Age': Age
}

df_in = pd.DataFrame([inp])

# Add engineered features if the model was trained with them
# 1) Glucose_BMI interaction (if expected)
if 'Glucose_BMI' in expected_cols and 'Glucose_BMI' not in df_in.columns:
    df_in['Glucose_BMI'] = df_in['Glucose'] * df_in['BMI']

# 2) Age_bin (use same bins used during training)
if 'Age_bin' in expected_cols and 'Age_bin' not in df_in.columns:
    try:
        df_in['Age_bin'] = pd.cut(df_in['Age'], bins=[20,30,40,50,60,100], labels=False)
    except Exception:
        df_in['Age_bin'] = np.nan

# Ensure all expected columns exist in input (fill missing with NaN)
for c in expected_cols:
    if c not in df_in.columns:
        df_in[c] = np.nan

# Reorder columns to expected order if available
if expected_cols:
    try:
        df_in = df_in[expected_cols]
    except Exception:
        pass

# Predict button
if st.sidebar.button('Predict'):

    # Display input summary
    with st.expander('Input summary'):
        st.write(df_in.T)

    # Make prediction
    try:
        proba = model.predict_proba(df_in)[:,1][0]
        pred_label = 1 if proba >= threshold else 0

        st.markdown('### Prediction')
        st.write('**Diabetic**' if pred_label==1 else '**Non-diabetic**')
        st.write(f'Probability (positive class): {proba:.3f}')
        st.write(f'Used threshold: {threshold:.2f}')

        # Logging
        if log_predictions:
            log_path = 'prediction_log.csv'
            log_row = {
                'timestamp': datetime.datetime.utcnow().isoformat(),
                'Pregnancies': float(df_in.get('Pregnancies', pd.Series([np.nan]))[0]),
                'Glucose': float(df_in.get('Glucose', pd.Series([np.nan]))[0]),
                'BloodPressure': float(df_in.get('BloodPressure', pd.Series([np.nan]))[0]),
                'SkinThickness': float(df_in.get('SkinThickness', pd.Series([np.nan]))[0]),
                'Insulin': float(df_in.get('Insulin', pd.Series([np.nan]))[0]),
                'BMI': float(df_in.get('BMI', pd.Series([np.nan]))[0]),
                'DiabetesPedigreeFunction': float(df_in.get('DiabetesPedigreeFunction', pd.Series([np.nan]))[0]),
                'Age': int(df_in.get('Age', pd.Series([np.nan]))[0]) if pd.notnull(df_in.get('Age', pd.Series([np.nan]))[0]) else None,
                'probability': float(proba),
                'pred_label': int(pred_label),
                'threshold': float(threshold)
            }
            # include engineered columns if present
            if 'Glucose_BMI' in df_in.columns:
                log_row['Glucose_BMI'] = float(df_in['Glucose_BMI'].iloc[0]) if pd.notnull(df_in['Glucose_BMI'].iloc[0]) else None
            if 'Age_bin' in df_in.columns:
                log_row['Age_bin'] = int(df_in['Age_bin'].iloc[0]) if pd.notnull(df_in['Age_bin'].iloc[0]) else None

            df_log_row = pd.DataFrame([log_row])
            if not os.path.exists(log_path):
                df_log_row.to_csv(log_path, index=False)
            else:
                df_log_row.to_csv(log_path, index=False, mode='a', header=False)
            st.success(f'Logged prediction to {log_path}')

        # SHAP explanations (optional)
        # --- SHAP explanations (robust) ---
        if enable_shap:
            try:
                import shap
                import matplotlib.pyplot as plt

                st.write('Computing SHAP explanations — this may take a moment...')

                # Access preprocessor and classifier from the saved pipeline
                preprocessor = model.named_steps['preprocessor']
                clf = model.named_steps['clf']

                # Preprocess the input (transform returns numpy array)
                X_pre = preprocessor.transform(df_in)  # shape (1, n_features)

                # Use interventional perturbation to avoid TreeExplainer leaf coverage issues
                # This is robust across many tree ensembles
                explainer = shap.TreeExplainer(clf, feature_perturbation="interventional")
                shap_values = explainer.shap_values(X_pre)

                # For binary classification shap_values is often a list [neg_class, pos_class]
                if isinstance(shap_values, list):
                    sv = shap_values[1]    # use positive-class contributions
                else:
                    sv = shap_values

                # Single-sample contributions
                sv_sample = sv[0]  # shape (n_features,)

                # Feature names from preprocessor (same order as transformed features)
                try:
                    feature_names = list(preprocessor.transformers[0][2])
                except Exception:
                    # Fallback: use dataframe columns if transformer doesn't expose names
                    feature_names = list(df_in.columns)

                # Build a simple horizontal bar chart of SHAP contributions (signed)
                # Show the top-k absolute contributors for readability
                abs_contrib = np.abs(sv_sample)
                order = np.argsort(abs_contrib)[::-1]
                topk = min(10, len(feature_names))
                top_idx = order[:topk]

                labels = [feature_names[i] for i in top_idx][::-1]       # reverse for barh
                values = [sv_sample[i] for i in top_idx][::-1]

                fig, ax = plt.subplots(figsize=(8, 4))
                colors = ['#d62728' if v < 0 else '#1f77b4' for v in values]  # negative red, positive blue
                ax.barh(labels, values, color=colors)
                ax.set_xlabel('SHAP value (impact on model output — positive increases diabetes probability)')
                ax.set_title('Per-feature contributions (SHAP) — positive class')
                plt.tight_layout()
                st.pyplot(fig)

            except Exception as e:
                st.error(f'Could not compute SHAP values: {e}')

                # Fallback: show model feature importances for a quick interpretability cue
                try:
                    import matplotlib.pyplot as plt
                    fi = clf.feature_importances_
                    try:
                        feature_names = list(preprocessor.transformers[0][2])
                    except Exception:
                        feature_names = list(df_in.columns)

                    idx = np.argsort(fi)[-10:]  # top 10
                    fig, ax = plt.subplots(figsize=(8,4))
                    ax.barh([feature_names[i] for i in idx], fi[idx])
                    ax.set_title('Model feature importances (fallback)')
                    ax.set_xlabel('Importance')
                    plt.tight_layout()
                    st.pyplot(fig)
                except Exception:
                    # if fallback also fails, just show message
                    st.info('SHAP and fallback feature-importance plot both failed. See console for details.')
                    import traceback
                    print('SHAP fallback error:\n', traceback.format_exc())


    except Exception as e:
        st.error(f'Error making prediction: {e}')

st.markdown('---')
st.write('App instructions: Place `best_rf_pipeline.joblib` in the same directory. Run:')
st.code('streamlit run streamlit_app.py')
