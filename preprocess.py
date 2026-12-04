"""preprocess.py - text cleaning used by training, prediction and the app."""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download the stop-word list once (does nothing if already present)
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def clean(text):
    """Return cleaned text: lowercase, no links, letters only,
    no stop words, stemmed words."""
    text = str(text).lower()                            # 1. lowercase
    text = re.sub(r"http\S+", " ", text)                # 2. remove links
    text = re.sub(r"[^a-z\s]", " ", text)               # 3. keep letters only
    words = text.split()                                # 4. tokenize
    words = [w for w in words if w not in STOP_WORDS]   # 5. stop words
    words = [STEMMER.stem(w) for w in words]            # 6. stemming
    return " ".join(words)
