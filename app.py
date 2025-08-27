import streamlit as st
import joblib
import numpy as np
import tensorflow as tf

# Use a cache to load models only once
@st.cache_resource
def load_models():
    """Load all necessary models and preprocessors."""
    try:
        svm_model = joblib.load('svm_classifier.pkl')
        nn_model = tf.keras.models.load_model('nn_classifier.keras')
        tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
        return svm_model, nn_model, tfidf_vectorizer, label_encoder
    except FileNotFoundError:
        return None, None, None, None

# Load everything
svm_model, nn_model, tfidf_vectorizer, label_encoder = load_models()

# --- Streamlit App Interface ---
st.set_page_config(page_title="Code Review Classifier", layout="wide")
st.title("🤖 Dual Model Code Review Classifier")
st.write("Enter a code review comment to classify it using both an **SVM** and a **Neural Network** model.")

# Check if models loaded correctly
if svm_model is None or nn_model is None:
    st.error("Model files not found. Please run the training cell first to generate the model files.")
else:
    # Text Input Area
    user_input = st.text_area("Enter your code review comment here:", height=150, placeholder="e.g., 'This variable name is too short'")

    # Prediction Button
    if st.button("Classify Comment"):
        if user_input:
            # --- SVM Prediction ---
            svm_prediction = svm_model.predict([user_input])[0]

            # --- Neural Network Prediction ---
            review_tfidf = tfidf_vectorizer.transform([user_input]).toarray()
            predicted_logits_nn = nn_model.predict(review_tfidf, verbose=0)
            predicted_probs_nn = tf.nn.softmax(predicted_logits_nn).numpy()
            predicted_index_nn = np.argmax(predicted_probs_nn, axis=1)[0]
            nn_prediction = label_encoder.inverse_transform([predicted_index_nn])[0]

            # --- Display Results ---
            st.subheader("Model Predictions:")
            col1, col2 = st.columns(2)
            with col1:
                st.info("Support Vector Machine (SVM)")
                st.write(f"Predicted Category: **{svm_prediction}**")

            with col2:
                st.warning("Neural Network (NN)")
                st.write(f"Predicted Category: **{nn_prediction}**")
        else:
            st.warning("Please enter a comment to classify.")
