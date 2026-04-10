import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix

def train_model():
    fake = pd.read_csv("Fake.csv")
    real = pd.read_csv("True.csv")

    fake["label"] = "FAKE"
    real["label"] = "REAL"

    data = pd.concat([fake, real])
    
    # 🚀 ACCURACY FIX: Combine title and text to catch headline patterns
    data["full_text"] = data["title"] + " " + data["text"]
    data = data[["full_text", "label"]]

    def clean_text(text):
        text = text.lower()
        # Keep letters and some punctuation useful for sentiment/style
        text = re.sub(r'[^a-zA-Z\s?!.]', '', text)
        return text

    data["full_text"] = data["full_text"].apply(clean_text)

    X = data["full_text"]
    y = data["label"]

    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.8, ngram_range=(1,2))
    X_vectorized = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized, y, test_size=0.2, random_state=42
    )

    # 🚀 ACCURACY FIX: PassiveAggressiveClassifier with Calibration for Confidence Scores
    base_model = PassiveAggressiveClassifier(max_iter=100)
    model = CalibratedClassifierCV(base_model, cv=3)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    return model, vectorizer, accuracy, cm
