import streamlit as st
import pickle

# -------------------------------------
# Page Configuration
# -------------------------------------
st.set_page_config(
    page_title="Gym Feedback Sentiment Analyzer",
    page_icon="💪",
    layout="centered"
)

# -------------------------------------
# Load Model & Vectorizer
# -------------------------------------
with open("sentiment_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

# -------------------------------------
# Title
# -------------------------------------
st.title("💪 Gym Feedback Sentiment Analyzer")

st.write(
    "Analyze gym member reviews using **Natural Language Processing (NLP)**."
)

st.divider()

# -------------------------------------
# User Input
# -------------------------------------
review = st.text_area(
    "✍️ Enter Gym Feedback",
    placeholder="Example: The trainers are friendly and the gym is very clean."
)

# -------------------------------------
# Prediction
# -------------------------------------
if st.button("🔍 Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")
    else:

        review_vector = vectorizer.transform([review])

        prediction = model.predict(review_vector)[0]

        probabilities = model.predict_proba(review_vector)[0]

        confidence = max(probabilities) * 100

        st.divider()

        if prediction == "Positive":
            st.success(f"😊 Sentiment : {prediction}")

        elif prediction == "Negative":
            st.error(f"😞 Sentiment : {prediction}")

        else:
            st.info(f"😐 Sentiment : {prediction}")

        st.write(f"**Confidence Score:** {confidence:.2f}%")

st.divider()

st.caption("Developed using Python • Scikit-learn • TF-IDF • Streamlit")