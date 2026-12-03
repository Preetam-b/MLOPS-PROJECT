import re
import string
import logging

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

logger=logging.getLogger("Preprocessing_Utility")

try:
    nltk.download("stopwords",quiet=True)
    nltk.download("wordnet",quiet=True)
    nltk.download("omw-1.4",quiet=True)
except Exception as e:
    logger.warning("NLTK download skipped: %s",e)

STOP_WORDS=set(stopwords.words("english"))-{"no","not","nor"}
LEEMMATIZER=WordNetLemmatizer()

HTML_PATTERN=re.compile(r"<.*?>")
URL_PATTERN=re.compile(r"https?://\S+|www\.\S+")
DIGIT_PATTERN=re.compile(r"\d+")
PUNCT_PATTERN=re.compile(f"[{re.escape(string.punctuation)}]")
SPACE_PATTERN=re.compile(r"\s+")

def preprocess_text(text):
    try:
        if not isinstance(text,str):
            return ""
        text=text.lower()
        text=HTML_PATTERN.sub(" ",text)
        text=URL_PATTERN.sub(" ",text)
        text=DIGIT_PATTERN.sub(" ",text)
        text=PUNCT_PATTERN.sub(" ",text)
        text=SPACE_PATTERN.sub(" ",text).strip()

        words=[w for w in text.split() if w not in STOP_WORDS]
        words=[LEEMMATIZER.lemmatize(w) for w in words]
        return " ".join(words)
    except Exception as e:
        logger.error("Preprocessing failed: %s,e")
        raise

def removal_small_sentences(df,column="text",min_words=3):
    try:
        mask=df[column].apply(lambda x:len(str(x).split())) >=min_words
        return df[mask].reset_index(drop=True)
    except Exception as e:
        logger.error("remove_small_sentences failed: %s",e)
        raise