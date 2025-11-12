# src/train_model.py
import os
import joblib
import argparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pandas as pd
from data_prep import load_and_prepare

MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

def train(csv_path='data/spam_sample.csv', test_size=0.2, random_state=42):
    df = load_and_prepare(csv_path)
    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                        test_size=test_size,
                                                        random_state=random_state,
                                                        stratify=y if len(y.unique())>1 else None)
    # Vectorizer
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # Model
    clf = MultinomialNB()
    clf.fit(X_train_tfidf, y_train)

    # Evaluate
    X_test_tfidf = vectorizer.transform(X_test)
    preds = clf.predict(X_test_tfidf)
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Classification report:\n", classification_report(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    # Save model & vectorizer
    joblib.dump(clf, os.path.join(MODEL_DIR, 'nb_model.joblib'))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, 'tfidf_vectorizer.joblib'))
    print(f"Model and vectorizer saved to {MODEL_DIR}/")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='data/spam_sample.csv')
    args = parser.parse_args()
    train(args.csv)
