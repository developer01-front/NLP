# feature_extraction.py

import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import re

# -----------------------------
# Step 0: Download NLTK stopwords
# -----------------------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# -----------------------------
# Step 1: Sample dataset
# -----------------------------
dataset = [
    "I loved the movie! It was fantastic and thrilling.",
    "The film was boring and too long, I did not enjoy it.",
    "What an amazing performance by the actors!",
    "Terrible movie. I will not recommend it to anyone.",
    "It was a good movie with an interesting storyline."
]

# -----------------------------
# Step 2: Preprocessing function
# -----------------------------
def preprocess(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    # Tokenize and remove stopwords
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

processed_dataset = [preprocess(doc) for doc in dataset]

print("Processed Dataset:")
for i, doc in enumerate(processed_dataset):
    print(f"Doc {i+1}: {doc}")
print("\n" + "-"*50 + "\n")

# -----------------------------
# Step 3: Bag-of-Words (BoW)
# -----------------------------
bow_vectorizer = CountVectorizer()
bow_features = bow_vectorizer.fit_transform(processed_dataset)

print("Bag-of-Words Feature Names:")
print(bow_vectorizer.get_feature_names_out())
print("\nBoW Representation (array):")
print(bow_features.toarray())
print("\n" + "-"*50 + "\n")

# -----------------------------
# Step 4: TF-IDF
# -----------------------------
tfidf_vectorizer = TfidfVectorizer()
tfidf_features = tfidf_vectorizer.fit_transform(processed_dataset)

print("TF-IDF Feature Names:")
print(tfidf_vectorizer.get_feature_names_out())
print("\nTF-IDF Representation (array):")
print(tfidf_features.toarray())
