import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("../model/sentiment_model.pkl")
tfidf = joblib.load("../model/tfidf_vectorizer.pkl")

st.title("Twitter Sentiment Analysis 🔥")
st.write("Enter a tweet and the model will predict the sentiment.")

tweet = st.text_area("Enter Tweet Here")

if st.button("Predict Sentiment"):
    if tweet.strip() == "":
        st.warning("⚠ Please enter a tweet")
    else:
        vectorized = tfidf.transform([tweet])
        prediction = model.predict(vectorized)[0]

        if prediction == "Positive":
            st.success(f"🙂 Sentiment: {prediction}")
        elif prediction == "Negative":
            st.error(f"☹ Sentiment: {prediction}")
        elif prediction == "Neutral":
            st.info(f"😐 Sentiment: {prediction}")
        else:
            st.write(f"🔍 Sentiment: {prediction}")
