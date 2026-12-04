import numpy as np
import pandas as pd
import os
import re 
import nltk
import sys
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from src.logger import logging
nltk.download('wordnet')
nltk.download('stopwords')

CONTRACTION_RULES=[
    (re.compile(r"\bwon't\b"),"will not"),
    (re.compile(r"\bcan't\b"),"can not"),
    (re.compile(r"\bain't\b"),"is not"),
    (re.compile(r"n't\b")," not"),
]

def expand_negations(text):
    try:
        text=text.replace("\u2019","'")
        for pattern,replacement in CONTRACTION_RULES:
            text=pattern.sub(replacement,text)
        return text
    except Exception as e:
        logging.error('expand_negations failed: %s',e)
        raise

def preprocess_dataframe(df,col='text'):
    try:
        lemmatizer=WordNetLemmatizer()
        stop_words=set(stopwords.words('english'))-{'no','not','nor'}
        
        def preprocess_text(text):
            text=text.lower()
            text=expand_negations(text)
            text=re.sub(r'<.*?>',' ',text)
            text=re.sub(r'https?://\S+|www\.\S+',' ',text)
            text=re.sub(r'\d+',' ',text)
            text=re.sub('[%s]' % re.escape(string.punctuation),' ',text)
            text=re.sub(r'\s+',' ',text).strip()
            text=" ".join([word for word in text.split() if word not in stop_words])
            text=" ".join([lemmatizer.lemmatize(word) for word in text.split()])
            return text
        
        df[col]=df[col].astype(str).apply(preprocess_text)
        n_empty=(df[col].str.len()==0).sum()
        logging.info("Data Preprocessing completed (%d empty review after cleaning)",n_empty)
        return df
    except KeyError as e:
        logging.error("Column %s not found in the dataframe",e)
        raise
    except Exception as e:
        logging.error("Error during text preprocessing: %s",e)
        raise


def main():
    try:
        train_data=pd.read_csv('./data/raw/train.csv')
        test_data=pd.read_csv('./data/raw/test.csv')
        logging.info('data loaded properly')

        train_processed_data=preprocess_dataframe(train_data,'review')
        test_processed_data=preprocess_dataframe(test_data,'review')

        data_path=os.path.join("./data","interim")
        os.makedirs(data_path,exist_ok=True)

        train_processed_data.to_csv(os.path.join(data_path,"train_processed.csv"),index=False)
        test_processed_data.to_csv(os.path.join(data_path,"test_processed.csv"),index=False)

        logging.info('Processed data saved to %s',data_path)
    except Exception as e:
        logging.error("Failed to complete the data transformation process : %s",e)
        print(f"Error : {e}")
        sys.exit(1)

if __name__=="__main__":
    main()
        