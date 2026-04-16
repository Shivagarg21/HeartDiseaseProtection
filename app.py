import streamlit as st
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False


st.set_page_config(page_title="CardioPredict", layout="wide", initial_sidebar_state="expanded")

# ---------------- SIMPLE CSS ----------------
st.markdown(
    """
    <style>
    .card { padding: 18px; border-radius: 12px; box-shadow: 0 6px 18px rgba(0,0,0,0.06); background: #ffffff; }
    h1 { text-align: center; color: #0b356b; margin-bottom: 6px; }
    .subtitle { text-align: center; color: #475569; margin-bottom: 18px; }
    .muted { color: #6b7280; font-size: 0.95rem; }
    .result-box { padding: 16px; border-radius: 10px; margin-top: 12px; font-size: 15px; }
    .low-risk { background-color: #e6fffa; color: #065f46; border-left: 6px solid #38b2ac; }
    .high-risk { background-color: #fff5f5; color: #7f1d1d; border-left: 6px solid #e53e3e; }
    div.stButton > button { background: linear-gradient(135deg, #2563eb, #1e40af); color: white; font-size: 15px; border-radius: 8px; padding: 10px 12px; border: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- SIDEBAR ----------------
st.sidebar.title("CardioPredict Settings")
st.sidebar.markdown("**Model path**")
model_path_input = st.sidebar.text_input("Model path", value="heart_model.pkl", help="Path to your pickled classifier (heart_model.pkl)")
st.sidebar.markdown("---")
st.sidebar.markdown("**About**")
st.sidebar.info("CardioPredict provides an estimated cardiovascular risk probability for demonstration purposes only.")

# ---------------- MODEL LOADING ----------------
@st.cache_resource
def load_model(path_str: str):
    path = Path(path_str)
    if not path.exists():
        return None, f"Model file not found at {path}"
    try:
        with open(path, "rb") as f:
            m = pickle.load(f)
        if not (hasattr(m, "predict_proba") or hasattr(m, "predict")):
            return None, "Loaded object is not a classifier with predict_proba or predict"
        return m, None
    except Exception as e:
        return None, f"Error loading model: {e}"

model, model_error = load_model(model_path_input)

# ---------------- APP HEADER ----------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.title("CardioPredict")
st.markdown("<div class='subtitle'>Cardiovascular Risk Assessment Tool</div>", unsafe_allow_html=True)
st.markdown("---")

# ---------------- INPUT FORM (SIDEBAR) ----------------
with st.sidebar.form("patient_form", clear_on_submit=False):
    st.markdown("## Patient Input")
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=50, step=1, help="Typical adult range 30–80")
    sex = st.selectbox("Sex", ["Male", "Female"], help="Biological sex")
    cp = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=300, value=120, step=1)
    chol = st.number_input("Cholesterol (mg/dl)", min_value=50, max_value=800, value=200, step=1)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
    restecg = st.selectbox("Resting ECG", ["Normal", "ST-T abnormality", "Left ventricular hypertrophy"])
    thalach = st.number_input("Max Heart Rate", min_value=50, max_value=250, value=150, step=1)
    exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox("ST Segment Slope", ["Upsloping", "Flat", "Downsloping"])
    ca = st.selectbox("Major Vessels (0–4)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])
    submit = st.form_submit_button("Generate Risk Prediction")

# ---------------- VALIDATION & ENCODING ----------------
def validate_inputs():
    errors = []
    if age < 1 or age > 120:
        errors.append("Age out of range")
    if trestbps < 50 or trestbps > 300:
        errors.append("Resting BP out of range")
    if chol < 50 or chol > 800:
        errors.append("Cholesterol out of range")
    if oldpeak < 0 or oldpeak > 10:
        errors.append("Oldpeak out of range")
    return errors

cp_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}
restecg_map = {"Normal": 0, "ST-T abnormality": 1, "Left ventricular hypertrophy": 2}
slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}

# ---------------- PREDICTION & OUTPUT ----------------
if not submit:
    st.info("Fill the patient details in the sidebar and click Generate Risk Prediction.")
else:
    validation_errors = validate_inputs()
    if validation_errors:
        for e in validation_errors:
            st.error(e)
        st.stop()

    if model is None:
        st.error("Model not available. " + (model_error or "Please provide a valid model file path in the sidebar."))
        st.stop()

    # Encode inputs
    sex_enc = 1 if sex == "Male" else 0
    fbs_enc = 1 if fbs == "Yes" else 0
    exang_enc = 1 if exang == "Yes" else 0
    cp_enc = cp_map[cp]
    restecg_enc = restecg_map[restecg]
    slope_enc = slope_map[slope]
    thal_enc = thal_map[thal]

    input_data = np.array([[age, sex_enc, cp_enc, trestbps, chol, fbs_enc,
                            restecg_enc, thalach, exang_enc, oldpeak,
                            slope_enc, ca, thal_enc]])

    # Predict probability with fallback
    try:
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_data)[0][1]
        else:
            pred = model.predict(input_data)[0]
            probability = float(pred)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    risk_percent = float(round(probability * 100, 2))
    risk_label = "High Risk" if risk_percent > 50 else "Low Risk"

    # Top row: metrics and gauge
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### Risk Summary")
        st.metric(label="Risk Category", value=risk_label, delta=f"{risk_percent}%")
        st.markdown(f"<div class='muted'>Estimated probability of cardiovascular event</div>", unsafe_allow_html=True)
        st.progress(min(max(int(risk_percent), 0), 100))

        if risk_percent > 50:
            st.markdown(
                f"<div class='result-box high-risk card'><strong>High Risk</strong><br>Estimated Risk: {risk_percent}%<br>Recommend medical consultation and further testing.</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div class='result-box low-risk card'><strong>Low Risk</strong><br>Estimated Risk: {risk_percent}%<br>Encourage healthy lifestyle and routine follow-up.</div>",
                unsafe_allow_html=True
            )

    with col2:
        st.markdown("### Visual Risk Gauge")
        if PLOTLY_AVAILABLE:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_percent,
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#1f77b4"},
                    'steps': [
                        {'range': [0, 30], 'color': "#e6fffa"},
                        {'range': [30, 60], 'color': "#fff7ed"},
                        {'range': [60, 100], 'color': "#fff5f5"}
                    ],
                    'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 50}
                },
                number={'suffix': "%"}
            ))
            fig.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Install plotly for an interactive gauge. Showing numeric risk instead.")
            st.write(f"**Risk**: {risk_percent}%")

    st.markdown("---")

    # Feature overview chart
    features = ["Age", "Sex", "Chest Pain", "BP", "Cholesterol", "FBS", "ECG", "Max HR", "Ex Angina", "Oldpeak", "Slope", "Vessels", "Thal"]
    values = [age, sex_enc, cp_enc, trestbps, chol, fbs_enc, restecg_enc, thalach, exang_enc, oldpeak, slope_enc, ca, thal_enc]
    df = pd.DataFrame({"Feature": features, "Value": values})

    st.markdown("### Patient Parameters Overview")
    if PLOTLY_AVAILABLE:
        fig2 = px.bar(df, x="Feature", y="Value", color="Feature", height=340)
        fig2.update_layout(showlegend=False, xaxis_tickangle=-45, margin=dict(t=10, b=80))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.bar_chart(df.set_index("Feature"))

    # Optional: show feature importances if model supports it
    if hasattr(model, "feature_importances_"):
        st.markdown("### Model Feature Importances")
        try:
            importances = model.feature_importances_
            fi_df = pd.DataFrame({"Feature": features, "Importance": importances})
            fi_df = fi_df.sort_values("Importance", ascending=False)
            st.table(fi_df.reset_index(drop=True))
        except Exception:
            st.info("Could not extract feature importances from the model.")

    # Summary report
    st.markdown("### Summary Report")
    st.markdown(f"- **Risk**: {risk_percent}% ({risk_label})")
    st.markdown(f"- **Inputs**: Age {age}, Sex {sex}, BP {trestbps} mm Hg, Chol {chol} mg/dl, Max HR {thalach}")
    st.markdown("**Note**: This tool is for informational purposes only and does not replace professional medical advice.")

st.markdown("</div>", unsafe_allow_html=True)