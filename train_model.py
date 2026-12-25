
import pandas as pd
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("Loading datasets...")

# Load datasets
true_news = pd.read_csv("data/True.csv")
fake_news = pd.read_csv("data/Fake.csv")

# Add labels
true_news["label"] = 1
fake_news["label"] = 0

# Combine datasets
data = pd.concat([true_news, fake_news], ignore_index=True)

# Combine title and text
data["content"] = data["title"].fillna("") + " " + data["text"].fillna("")

# Remove empty rows
data = data.dropna(subset=["content"])

# Shuffle data
data = data.sample(frac=1, random_state=42)

print("Total news articles:", len(data))

# Split input and output
X = data["content"]
y = data["label"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

print("Training machine learning model...")

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vector, y_train)

# Test model
predictions = model.predict(X_test_vector)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model and vectorizer
with open("fake_news_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel saved successfully!")
