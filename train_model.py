# ============================================
# Gym Feedback Sentiment Analysis - Model Training
# ============================================

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------------------
# Load Dataset
# --------------------------------------------
df = pd.read_csv("gym_reviews.csv")

print("First 5 Records:")
print(df.head())

# --------------------------------------------
# Features and Target
# --------------------------------------------
X = df["Review"]
y = df["Sentiment"]

# --------------------------------------------
# Convert Text to Numbers (TF-IDF)
# --------------------------------------------
vectorizer = TfidfVectorizer(stop_words='english')

X_vectorized = vectorizer.fit_transform(X)

# --------------------------------------------
# Split Dataset
# --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------------
# Train Logistic Regression Model
# --------------------------------------------
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# --------------------------------------------
# Test Model
# --------------------------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --------------------------------------------
# Save Model
# --------------------------------------------
with open("sentiment_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

# --------------------------------------------
# Save TF-IDF Vectorizer
# --------------------------------------------
with open("vectorizer.pkl", "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("\n✅ Model saved as sentiment_model.pkl")
print("✅ Vectorizer saved as vectorizer.pkl")