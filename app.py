import pandas as pd
import pickle as pk
import streamlit as st

model = pk.load(open("C:/Users/Arun Raghav/Desktop/ML Projects/House_prediction_model.pkl", "rb"))


st.header('Banglor House Prices Predictor')
data = pd.read_csv('C:/Users/Arun Raghav/Desktop/ML Projects/Cleaned_data.csv')

loc = st.selectbox('Choose the location',data['location'].unique())
sqft = st.number_input('Enter Total Sqft')
beds = st.number_input('Enter No Of Bedrooms')
bath = st.number_input('Enter No of Bathrooms')
balc = st.number_input('Enter No of Balconies')


input_df = pd.DataFrame([[loc,sqft,bath,balc,beds]],columns=['location','total_sqft','bath','balcony','bedrooms'])

if st.button("Predict Price"):
    output = model.predict(input_df)
    st.success(f" Price of the House is ₹ {output[0] * 100000:,.0f}")

