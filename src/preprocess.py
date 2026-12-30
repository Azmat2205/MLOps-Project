import os
import re
import ast
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Project paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "Sentiment Analysis for Mental Health (dataset)"
)

RAW_FILE = os.path.join(
    DATASET_DIR,
    "Sentiment Analysis for Mental Health (original dataset).csv"
)

OUTPUT_FILE = os.path.join(
    DATASET_DIR,
    "preprocessed_data.csv"
)

# Download required NLTK resources if missing
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

print("Loading original dataset...")

df = pd.read_csv(RAW_FILE)

# Remove unnecessary column
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# Remove missing statements and empty records
df["statement"] = df["statement"].astype("string").str.strip()
df["statement"] = df["statement"].replace("", pd.NA)
df = df.dropna(subset=["statement", "status"]).copy()

# Lowercase text
df["clean_text"] = df["statement"].str.lower()

# Remove punctuation
def remove_punctuation(text):
    return re.sub(r"[^\w\s]", "", text)

df["clean_text"] = df["clean_text"].apply(remove_punctuation)

# Tokenization
df["tokens"] = df["clean_text"].apply(word_tokenize)

# Stopword removal while retaining important negations
stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"not", "no", "never"}

def remove_stopwords(tokens):
    return [word for word in tokens if word not in stop_words]

df["tokens"] = df["tokens"].apply(remove_stopwords)

# Lemmatization
lemmatizer = WordNetLemmatizer()

def lemmatize_words(tokens):
    return [lemmatizer.lemmatize(word) for word in tokens]

df["tokens"] = df["tokens"].apply(lemmatize_words)

# Generate processed text
df["processed_text"] = df["tokens"].apply(
    lambda tokens: " ".join(tokens)
)

# Remove missing and empty processed text
df = df.dropna(subset=["processed_text", "status"])
df = df[df["processed_text"].str.strip() != ""].copy()
df.reset_index(drop=True, inplace=True)

# Save preprocessed dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nPreprocessing completed successfully!")
print("Final dataset shape:", df.shape)
print("Saved file:", OUTPUT_FILE)