import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load saved model, scaler, and expected columns
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "knn_heart_model.pkl")
scaler = joblib.load(BASE_DIR / "heart_scaler.pkl")
expected_columns = joblib.load(BASE_DIR / "heart_columns.pkl")

st.set_page_config(
    page_title="Heart Risk Assessment",
    page_icon=":material/cardiology:",
    layout="wide",
)

st.title("Heart Risk Assessment")
st.markdown(
    "Enter your clinical details to estimate heart disease risk using the "
    "saved KNN model."
)

with st.container(border=True):
    st.subheader("Patient information")

    profile_col, clinical_col = st.columns(2, gap="large")

    with profile_col:
        age = st.slider("Age", 18, 100, 40, key="age")
        sex = st.selectbox("Sex", ["M", "F"], key="sex")
        chest_pain = st.selectbox(
            "Chest pain type",
            ["ATA", "NAP", "TA", "ASY"],
            key="chest_pain",
        )
        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"],
            key="resting_ecg",
        )

    with clinical_col:
        resting_bp = st.number_input(
            "Resting blood pressure (mm Hg)",
            80,
            200,
            120,
            key="resting_bp",
        )
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            100,
            600,
            200,
            key="cholesterol",
        )
        fasting_bs = st.selectbox(
            "Fasting blood sugar > 120 mg/dL",
            [0, 1],
            key="fasting_bs",
        )
        max_hr = st.slider(
            "Maximum heart rate",
            60,
            220,
            150,
            key="max_hr",
        )
        exercise_angina = st.selectbox(
            "Exercise-induced angina",
            ["Y", "N"],
            key="exercise_angina",
        )
        oldpeak = st.slider(
            "Oldpeak (ST depression)",
            0.0,
            6.0,
            1.0,
            key="oldpeak",
        )
        st_slope = st.selectbox(
            "ST slope",
            ["Up", "Flat", "Down"],
            key="st_slope",
        )

st.space("small")

# When Predict is clicked
if st.button(
    "Analyze heart risk",
    type="primary",
    icon=":material/monitor_heart:",
    key="predict",
    width="stretch",
):

    # Create a raw input dictionary
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    # Create input dataframe
    input_df = pd.DataFrame([raw_input])

    # Fill in missing columns with 0s
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[expected_columns]

    # Scale the input
    scaled_input = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(scaled_input)[0]

    # Show result
    if prediction == 1:
        st.error(
            "High risk of heart disease",
            icon=":material/warning:",
        )
    else:
        st.success(
            "Low risk of heart disease",
            icon=":material/check_circle:",
        )

    st.caption(
        "This result is a screening estimate and not a medical diagnosis."
    )