import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Load trained model
# -----------------------------
with open("linkedin_model.pkl", "rb") as f:
    lr = pickle.load(f)

# Feature columns (must match training order)
feature_cols = [
    "income_clean",
    "educ_clean",
    "parent_clean",
    "married_clean",
    "female_clean",
    "age_clean"
]

# -----------------------------
# App Title
# -----------------------------
st.title("Who’s a LinkedIn User?")

st.write(
    """
This app predicts the probability that an individual uses LinkedIn based on
their demographic characteristics. Adjust the inputs on the left and click
'Predict LinkedIn Use' to see the result.
"""
)

# -----------------------------
# Sidebar inputs
# -----------------------------
st.sidebar.header("Input Parameters")

income = st.sidebar.slider("Income Level (1–9)", 1, 9, 7)
education = st.sidebar.slider("Education Level (1–8)", 1, 8, 6)

parent_choice = st.sidebar.selectbox("Parent of a child under 18?", ["No", "Yes"])
parent = 1 if parent_choice == "Yes" else 0

married_choice = st.sidebar.selectbox("Married?", ["No", "Yes"])
married = 1 if married_choice == "Yes" else 0

gender_choice = st.sidebar.selectbox("Gender", ["Male", "Female"])
female = 1 if gender_choice == "Female" else 0

age = st.sidebar.slider("Age", 18, 98, 40)

# -----------------------------
# Build DataFrame for prediction
# -----------------------------
input_df = pd.DataFrame({
    "income_clean": [income],
    "educ_clean": [education],
    "parent_clean": [parent],
    "married_clean": [married],
    "female_clean": [female],
    "age_clean": [age]
})

st.subheader("User Input Summary")
st.write(input_df)

# -----------------------------
# Make prediction
# -----------------------------
if st.button("Predict LinkedIn Use"):
    prob = lr.predict_proba(input_df)[0][1]
    pred = lr.predict(input_df)[0]

    st.subheader("Prediction Result")
    if pred == 1:
        st.success("This person is predicted to be a LinkedIn **user**.")
    else:
        st.warning("This person is predicted to be a LinkedIn **non-user**.")

    st.write(f"**Predicted probability of LinkedIn use:** {prob:.3f}")
