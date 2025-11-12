# src/data_prep.py
import pandas as pd
from utils import clean_text
import os

def load_and_prepare(csv_path='data/spam_sample.csv'):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at {csv_path}")
    df = pd.read_csv(csv_path, quoting=1, escapechar='\\', on_bad_lines='skip')

    # ensure required columns exist
    expected = {'id','label','from','to','subject','body'}
    if not expected.issubset(set(df.columns)):
        raise ValueError(f"CSV missing required columns. Need columns: {expected}")
    # combine subject + body
    df['text_raw'] = df['subject'].fillna('') + ' ' + df['body'].fillna('')
    # cleaned text
    df['text'] = df['text_raw'].apply(clean_text)
    # normalize labels to "spam" / "ham"
    df['label'] = df['label'].astype(str).str.lower().map(lambda x: 'spam' if 'spam' in x else 'ham')
    return df

if __name__ == '__main__':
    df = load_and_prepare()
    print("Sample processed rows:")
    print(df[['id','from','to','label','text']].head())
