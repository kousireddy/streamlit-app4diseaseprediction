import streamlit as st
import pickle

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🩺 Disease Prediction App")

st.write("Select symptoms and predict possible disease")

# User Inputs
fever = st.selectbox("Fever", [0, 1])
cough = st.selectbox("Cough", [0, 1])
headache = st.selectbox("Headache", [0, 1])
fatigue = st.selectbox("Fatigue", [0, 1])
body_pain = st.selectbox("Body Pain", [0, 1])

# Prediction button
if st.button("Predict Disease"):
    data = [[fever, cough, headache, fatigue, body_pain]]
    prediction = model.predict(data)

    st.success(f"Predicted Disease: {prediction[0]}")
