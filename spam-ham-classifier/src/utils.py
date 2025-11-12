# src/utils.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# make sure necessary NLTK data is downloaded (first run)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    """
    Basic cleaning: lowercase, remove urls/emails/nums, non-alpha, tokenize, remove stopwords, lemmatize.
    Returns cleaned string.
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    # remove urls and email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    # remove numbers and non-alphas (keep spaces)
    text = re.sub(r'[^a-z\s]', ' ', text)
    # tokenize using nltk
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return ' '.join(tokens)
