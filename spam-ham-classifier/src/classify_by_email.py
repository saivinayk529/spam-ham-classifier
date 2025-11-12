# src/classify_by_email.py
import os
import joblib
import argparse
import pandas as pd
from data_prep import load_and_prepare

MODEL_DIR = 'models'

def classify_for_email(email_id, csv_path='data/spam_sample.csv', save_csv=True):
    # load model & vectorizer
    model_path = os.path.join(MODEL_DIR, 'nb_model.joblib')
    vec_path = os.path.join(MODEL_DIR, 'tfidf_vectorizer.joblib')
    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        raise FileNotFoundError("Model or vectorizer not found. Run train_model.py first.")
    clf = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)

    df = load_and_prepare(csv_path)

    # If user passes 'new:<some text>' treat it as a single new raw email to classify
    if email_id.startswith('new:'):
        raw = email_id[len('new:'):].strip()
        x = vectorizer.transform([raw])
        pred = clf.predict(x)[0]
        print(f"Predicted label for provided text: {pred}")
        return

    # Filter rows where from==email_id or to==email_id
    matches = df[(df['from'].astype(str).str.lower() == email_id.lower()) |
                 (df['to'].astype(str).str.lower() == email_id.lower())].copy()

    if matches.empty:
        print(f"No messages found for email id: {email_id}")
        return

    X = matches['text']
    X_tfidf = vectorizer.transform(X)
    preds = clf.predict(X_tfidf)
    matches['predicted_label'] = preds

    # Print per-email result
    print(f"\nFound {len(matches)} messages for {email_id}\n")
    for idx, row in matches.iterrows():
        print("-----")
        print(f"Message ID: {row['id']}")
        print(f"From: {row['from']}  To: {row['to']}")
        print(f"Subject: {row['subject']}")
        print(f"Predicted: {row['predicted_label']}")
        print(f"Snippet: {row['text_raw'][:200]}")
    # Summary
    summary = matches['predicted_label'].value_counts()
    print("\nSummary count:\n", summary.to_string())

    if save_csv:
        out_file = f"data/{email_id.replace('@','_at_')}_classified.csv"
        matches.to_csv(out_file, index=False)
        print(f"\nSaved classified messages to: {out_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Classify messages for a given email id (from/to).")
    parser.add_argument('--email', required=True, help="Email id to classify messages for (or use new:<text> for a new text)")
    parser.add_argument('--csv', default='data/spam_sample.csv')
    args = parser.parse_args()
    classify_for_email(args.email, csv_path=args.csv)
