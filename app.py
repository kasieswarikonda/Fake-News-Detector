
import streamlit as st
import pickle

# Load trained model
with open("fake_news_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# Initialize session state
if "result" not in st.session_state:
    st.session_state.result = None

# Title
st.title("📰 Fake News & Misinformation Detector")

st.write(
    "An NLP and Machine Learning application "
    "that analyses news articles."
)

st.divider()

# RESULT AREA - DISPLAY AT THE TOP
result_area = st.container()

with result_area:
    if st.session_state.result is not None:
        st.subheader("Analysis Result")

        prediction = st.session_state.result["prediction"]
        confidence = st.session_state.result["confidence"]

        if prediction == 1:
            st.success("Prediction: Likely Reliable News 🟢")
        else:
            st.error("Prediction: Potentially Misleading News 🔴")

        st.metric("Model Confidence", f"{confidence:.2f}%")

        st.caption(
            "This is the model's confidence in its predicted class, "
            "not a verified probability that the news is true or false."
        )

        st.info(
            "This prediction is based on patterns learned from "
            "the training dataset. Please verify news using "
            "independent, trustworthy sources."
        )

        st.divider()

# INPUT SECTION
st.subheader("Enter News Article")

news_text = st.text_area(
    "Paste your news headline or article here:",
    height=200,
    placeholder="Enter news text..."
)

if st.button("🔍 Analyse News", use_container_width=True):

    if not news_text.strip():
        st.warning("Please enter some news text.")

    else:
        # Convert text into numerical features
        transformed_text = vectorizer.transform([news_text])

        # Predict
        prediction = model.predict(transformed_text)[0]

        # Calculate confidence
        probabilities = model.predict_proba(transformed_text)[0]
        confidence = max(probabilities) * 100

        # Store result
        st.session_state.result = {
            "prediction": int(prediction),
            "confidence": float(confidence)
        }

        # Refresh application
        st.rerun()

# Footer
st.divider()

st.caption(
    "Developed using Python, NLP, TF-IDF and Scikit-learn."
)
