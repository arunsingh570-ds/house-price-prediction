
import pandas as pd
import pickle as pk
import streamlit as st
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).parent

# Load trained model
model_path = BASE_DIR / "House_prediction_model.pkl"
data_path = BASE_DIR / "Cleaned_data.csv"

st.set_page_config(
    page_title="Bengaluru House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 Bengaluru House Price Predictor")
st.write("Predict house prices in Bengaluru using Machine Learning.")

# Load model and dataset
try:
    with open(model_path, "rb") as file:
        model = pk.load(file)

    data = pd.read_csv(data_path)

except FileNotFoundError as e:
    st.error(f"Required project file not found: {e.filename}")
    st.stop()

except Exception as e:
    st.error(f"Error loading model or dataset: {e}")
    st.stop()

# Input fields
loc = st.selectbox(
    "Choose the location",
    sorted(data["location"].dropna().unique())
)

sqft = st.number_input(
    "Enter Total Sqft",
    min_value=1.0,
    value=1000.0
)

beds = st.number_input(
    "Enter Number of Bedrooms",
    min_value=1,
    value=2,
    step=1
)

bath = st.number_input(
    "Enter Number of Bathrooms",
    min_value=1,
    value=2,
    step=1
)

balc = st.number_input(
    "Enter Number of Balconies",
    min_value=0,
    value=1,
    step=1
)

# Prediction
if st.button("Predict Price", type="primary"):

    input_df = pd.DataFrame(
        [[loc, sqft, bath, balc, beds]],
        columns=[
            "location",
            "total_sqft",
            "bath",
            "balcony",
            "bedrooms"
        ]
    )

    try:
        output = model.predict(input_df)

        st.success(
            f"Estimated House Price: ₹ {output[0] * 100000:,.0f}"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
