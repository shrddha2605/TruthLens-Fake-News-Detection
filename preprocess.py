
import pandas as pd
import re
import nltk

from pathlib import Path
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Download NLTK stopwords
nltk.download("stopwords", quiet=True)

# Initialize NLP tools
stop_words = set(stopwords.words("english"))

# Preserve important negative words
stop_words = stop_words - {"no", "not", "nor"}

stemmer = PorterStemmer()


# Text cleaning function
def clean_text(text):

    text = str(text)

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove numbers and special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Tokenization
    words = wordpunct_tokenize(text)

    # Remove stopwords and apply stemming
    cleaned_words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(cleaned_words)


# Load datasets
def load_and_preprocess_data():

    print("Loading datasets...")

    fake = pd.read_csv(BASE_DIR / "data" / "Fake.csv")
    real = pd.read_csv(BASE_DIR / "data" / "True.csv")

    # Assign labels
    fake["label"] = 0
    real["label"] = 1

    # Combine datasets
    df = pd.concat([fake, real], ignore_index=True)

    # Handle missing values
    df = df.dropna(subset=["title", "text"])

    # Remove duplicate articles
    df = df.drop_duplicates(subset=["title", "text"])

    # Combine title and article text
    df["content"] = df["title"] + " " + df["text"]

    print("Cleaning news articles...")

    # Apply NLP preprocessing
    df["clean_text"] = df["content"].apply(clean_text)

    # Remove empty cleaned articles
    df = df[df["clean_text"].str.strip() != ""]

    # Save processed dataset
    output_path = BASE_DIR / "data" / "cleaned_news.csv"
    df.to_csv(output_path, index=False)

    print("\nPreprocessing completed!")
    print("Total articles:", len(df))
    print("Fake articles:", (df["label"] == 0).sum())
    print("Real articles:", (df["label"] == 1).sum())
    print("Saved dataset:", output_path)

    return df


if __name__ == "__main__":
    load_and_preprocess_data()
