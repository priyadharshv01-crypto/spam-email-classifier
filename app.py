import streamlit as st
import joblib

st.title("Spam Email Classifier")

model = joblib.load("spam_model.pkl")

message = st.text_area("Enter your message")

if st.button("Predict"):
    if message.strip():
        pred = model.predict([message])[0]
        if pred == 1:
            st.error("Spam")
        else:
            st.success("Ham")
    else:
        st.warning("Please enter a message")