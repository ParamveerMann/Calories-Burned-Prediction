import streamlit as st
import pandas as pd
from src.pred import predict_calories

st.set_page_config(page_title="Calories Prediction", page_icon="🔥")
st.title("🔥 Calories Burned Prediction")
st.markdown("Fill in your exercise details to estimate calories burned.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    gender = col1.selectbox("Gender", options=["male", "female"])

    age         = col2.number_input("Age (years)",          min_value=1,    max_value=120,  value=25)
    height      = col1.number_input("Height (cm)",          min_value=50.0, max_value=250.0, value=170.0)
    weight      = col2.number_input("Weight (kg)",          min_value=10.0, max_value=300.0, value=70.0)
    duration    = col1.number_input("Duration (minutes)",   min_value=1,    max_value=300,  value=30)
    heart_rate  = col2.number_input("Heart Rate (bpm)",     min_value=40,   max_value=220,  value=90)
    body_temp   = col1.number_input("Body Temp (°C)",       min_value=35.0, max_value=42.0, value=37.0)

    submitted = st.form_submit_button("🔍 Predict Calories")

if submitted:
    input_df = pd.DataFrame([{
        'Gender':     gender,
        'Age':        age,
        'Height':     height,
        'Weight':     weight,
        'Duration':   duration,
        'Heart_Rate': heart_rate,
        'Body_Temp':  body_temp
    }])

    with st.spinner("Analyzing..."):
        result = predict_calories(input_df)

    st.success("Prediction Complete!")
    st.metric(label="Estimated Calories Burned", value=f"{result:.1f} kcal")