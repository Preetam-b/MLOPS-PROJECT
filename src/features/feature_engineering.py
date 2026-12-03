import numpy as np
import pandas as pd
import os
from sklearn.feature_extraction.text import CountVectorizer
import yaml
from src.logger import logging
import pickle
import sys

def load_params(params_path:str)->dict:
    try:
        with open(params_path,'r') as file:
            params=yaml.safe_load(file)
        logging.debug('Parameters retrieved from %s',params_path)
        return params
    except FileNotFoundError:
        logging.error('File not found: %s',params_path)
        raise
    except yaml.YAMLError as e:
        logging.error('YAML error : %s',e)
        raise
    except Exception as e:
        logging.error('Unexpected error : %s',e)
        raise

def load_data(file_path:str)->pd.DataFrame:
    try:
        df=pd.read_csv(file_path)
        df.fillna('',inplace=True)
        logging.info('Data loaded and Nans filled from %s',file_path)
        return df
    except pd.errors.ParserError as e:
        logging.error('Failed to parse the csv file: %s',e)
        raise
    except Exception as e:
        logging.error('Unexpected error occured while loading the data %s',e)
        raise

def apply_bow(train_data:pd.DataFrame,test_data:pd.DataFrame,max_features:int,ngram_min:int,ngram_max:int)->tuple:
    try:
        logging.info("Applying BOW...")
        vectorizer=CountVectorizer(max_features=max_features,ngram_range=(ngram_min,ngram_max))
        X_train=train_data['review'].values
        y_train=train_data['sentiment'].values
        X_test=test_data['review'].values
        y_test=test_data['sentiment'].values

        X_train_bow=vectorizer.fit_transform(X_train)
        X_test_bow=vectorizer.transform(X_test)

        train_df=pd.DataFrame(X_train_bow.toarray().astype(np.int16))
        train_df['label']=y_train

        test_df=pd.DataFrame(X_test_bow.toarray().astype(np.int16))
        test_df['label']=y_test

        os.makedirs('models',exist_ok=True)
        with open('models/vectorizer.pkl','wb') as f:
            pickle.dump(vectorizer,f)
        logging.info('Bag Of Words applied and data transformed')

        return train_df,test_df
    except Exception as e:
        logging.error('Erro during Bag Of Words Transformation %s',e)
        raise

def save_data(df:pd.DataFrame,file_path:str)->None:
    try:
        os.makedirs(os.path.dirname(file_path),exist_ok=True)
        df.to_csv(file_path,index=False)
        logging.info('Data saved to %s',file_path)
    except Exception as e:
        logging.error('Unexpecrted arror occured while saving the data : %s',e)
        raise

def main():
    try:
        params=load_params('params.yaml')
        fe_params=params["feature_engineering"]
        max_features=fe_params['max_features']
        #max_features=1000
        ngram_max=fe_params["ngram_max"]
        ngram_min=fe_params["ngram_min"]

        train_data=load_data('./data/interim/train_processed.csv')
        test_data=load_data('./data/interim/test_processed.csv')

        train_df,test_df=apply_bow(train_data,test_data,max_features,ngram_min,ngram_max)

        save_data(train_df,os.path.join("./data","processed","train_bow.csv"))
        save_data(test_df,os.path.join("./data","processed","test_bow.csv"))

    except Exception as e:
        logging.error('Failed to complete the feature engineering process: %s',e)
        print(f"Error : {e}")
        sys.exit(1)

if __name__=="__main__":
    main()