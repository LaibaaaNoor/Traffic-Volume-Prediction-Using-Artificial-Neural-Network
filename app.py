
import streamlit as st
import numpy as np
import joblib

from tensorflow.keras.models import load_model

# Load model and scaler
model = load_model("traffic_ann_model.h5")
scaler = joblib.load("scaler.pkl")

st.title("Traffic Volume Prediction Using ANN")

st.write("Enter traffic details")

junction = st.number_input("Junction", 1, 4)

hour = st.slider("Hour", 0, 23)

day = st.slider("Day", 1, 31)

month = st.slider("Month", 1, 12)

year = st.number_input("Year", 2015, 2030)

if st.button("Predict"):

    data = np.array([[junction, hour, day, month, year]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    st.success(f"Predicted Traffic Volume: {prediction[0][0]:.2f}")
