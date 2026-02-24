import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("🏦 Banking Intent Classifier")

user_input = st.text_input("Enter your banking query:")

if user_input:
    vec = vectorizer.transform([user_input])
    prediction = model.predict(vec)[0]
    st.write("Predicted Intent:", prediction)
