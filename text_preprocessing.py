# text_preprocessing.py

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import spacy
import re

# -----------------------------
# Step 0: Download NLTK data
# -----------------------------
nltk.download('punkt')
nltk.download('stopwords')

# Load SpaCy English model
nlp = spacy.load('en_core_web_sm')

# -----------------------------
# Step 1: Define preprocessing functions
# -----------------------------
def clean_text(text):
    """Lowercase and remove non-alphabetic characters"""
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def tokenize(text):
    return word_tokenize(text)

def remove_stopwords(tokens):
    return [word for word in tokens if word not in stop_words]

def stem_tokens(tokens):
    return [stemmer.stem(word) for word in tokens]

def lemmatize_tokens(tokens):
    doc = nlp(" ".join(tokens))
    return [token.lemma_ for token in doc]

def preprocess_text(text):
    """Full preprocessing pipeline"""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens_no_stop = remove_stopwords(tokens)
    stemmed = stem_tokens(tokens_no_stop)
    lemmatized = lemmatize_tokens(tokens_no_stop)
    return {
        "original": text,
        "tokens": tokens,
        "without_stopwords": tokens_no_stop,
        "stemmed": stemmed,
        "lemmatized": lemmatized
    }

# -----------------------------
# Step 2: Example corpus
# -----------------------------
documents = [
    "Natural language processing (NLP) is a fascinating field of AI.",
    "It involves analyzing text data from social media, news, and more.",
    "Text preprocessing includes tokenization, stemming, and lemmatization."
]

# -----------------------------
# Step 3: Apply preprocessing
# -----------------------------
for doc in documents:
    processed = preprocess_text(doc)
    print(f"Original: {processed['original']}")
    print(f"Tokens: {processed['tokens']}")
    print(f"Without Stopwords: {processed['without_stopwords']}")
    print(f"Stemmed: {processed['stemmed']}")
    print(f"Lemmatized: {processed['lemmatized']}")
    print("\n" + "-"*50 + "\n")
