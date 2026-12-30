import re
import joblib
import nltk
import streamlit as st

from pathlib import Path
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mental_health_final_pipeline.pkl"

# Download required NLTK resources
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(resource, quiet=True)

# Load trained ML pipeline
model = joblib.load(MODEL_PATH)

# Initialize preprocessing tools
stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"not", "no", "never"}

lemmatizer = WordNetLemmatizer()


# Text preprocessing function
def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # Tokenization
    tokens = word_tokenize(text)

    # Remove stopwords
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # Lemmatization
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    # Join tokens
    processed_text = " ".join(tokens)

    return processed_text


# Streamlit interface
st.set_page_config(
    page_title="Mental Health Text Classification",
    page_icon="🧠"
)

st.title("Mental Health Text Classification")

st.write(
    "Enter a text statement to predict its category "
    "using the trained machine learning model."
)

user_text = st.text_area(
    "Enter your statement:",
    height=150,
    placeholder="Write your text here..."
)

if st.button("Predict Category"):

    if user_text.strip():

       processed_text = preprocess_text(user_text)

       st.write("Processed text:", processed_text)

       prediction = model.predict([processed_text])

       st.write("Predicted category:", prediction[0])
    else:
        st.warning("Please enter some text.")

st.caption(
    "Educational text classification only. "
    "Predictions are not medical diagnoses."
)