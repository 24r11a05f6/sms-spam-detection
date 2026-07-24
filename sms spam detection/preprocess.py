"""
preprocess.py — Text Preprocessing Utilities for SMS Spam Detection

This module provides text cleaning and transformation functions
used throughout the SMS Spam Detection pipeline.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data (only runs once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


# Initialize stemmer and stopwords
stemmer = PorterStemmer()
STOP_WORDS = set(stopwords.words('english'))


def clean_text(text):
    """
    Clean and preprocess a single text message.

    Steps:
        1. Convert to lowercase
        2. Remove URLs
        3. Remove email addresses
        4. Remove phone numbers
        5. Remove punctuation and special characters
        6. Remove numbers
        7. Tokenize
        8. Remove stopwords
        9. Apply stemming
        10. Rejoin tokens

    Parameters
    ----------
    text : str
        Raw SMS message text.

    Returns
    -------
    str
        Cleaned and preprocessed text.
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # Remove phone numbers (various formats)
    text = re.sub(r'\b\d{10,}\b', '', text)
    text = re.sub(r'[\+\(]?\d{1,3}[\-\.\s]?\(?\d{1,4}\)?[\-\.\s]?\d{1,4}[\-\.\s]?\d{1,9}', '', text)

    # Remove punctuation and special characters
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenize
    tokens = text.split()

    # Remove stopwords and apply stemming
    tokens = [stemmer.stem(word) for word in tokens if word not in STOP_WORDS and len(word) > 1]

    return ' '.join(tokens)


def extract_features(text):
    """
    Extract numerical features from a raw text message.

    These features supplement TF-IDF for better classification.

    Parameters
    ----------
    text : str
        Raw SMS message text.

    Returns
    -------
    dict
        Dictionary of extracted features.
    """
    if not isinstance(text, str):
        text = ""

    features = {}

    # Message length (characters)
    features['msg_length'] = len(text)

    # Word count
    words = text.split()
    features['word_count'] = len(words)

    # Number of uppercase characters
    features['uppercase_count'] = sum(1 for c in text if c.isupper())

    # Ratio of uppercase characters
    features['uppercase_ratio'] = features['uppercase_count'] / max(len(text), 1)

    # Number of digits
    features['digit_count'] = sum(1 for c in text if c.isdigit())

    # Number of special characters
    features['special_char_count'] = sum(1 for c in text if c in string.punctuation)

    # Number of exclamation marks
    features['exclamation_count'] = text.count('!')

    # Number of question marks
    features['question_count'] = text.count('?')

    # Number of currency symbols
    features['currency_count'] = sum(1 for c in text if c in '$£€₹')

    # Contains URL
    features['has_url'] = 1 if re.search(r'http\S+|www\.\S+', text) else 0

    # Contains phone number
    features['has_phone'] = 1 if re.search(r'\b\d{10,}\b', text) else 0

    # Average word length
    features['avg_word_length'] = sum(len(w) for w in words) / max(len(words), 1)

    return features


if __name__ == "__main__":
    # Quick test
    test_messages = [
        "CONGRATULATIONS! You've won $1,000,000!!! Claim NOW at http://bit.ly/prize",
        "Hey, are we still meeting for coffee at 4pm today?",
        "URGENT: Your account has been compromised. Verify at www.fake-bank.com",
        "Mom said dinner is at 7. Don't be late!",
    ]

    print("=" * 60)
    print("TEXT PREPROCESSING TEST")
    print("=" * 60)

    for msg in test_messages:
        cleaned = clean_text(msg)
        feats = extract_features(msg)
        print(f"\nOriginal : {msg}")
        print(f"Cleaned  : {cleaned}")
        print(f"Features : length={feats['msg_length']}, words={feats['word_count']}, "
              f"caps={feats['uppercase_count']}, url={feats['has_url']}")
        print("-" * 60)
