import numpy as np
import pandas as pd
import os
import sys
from sklearn.model_selection import train_test_split
import yaml
import logging
from src.logger import logging
from src.connections import s3_connection
from dotenv import load_dotenv
load_dotenv()

#we create an yaml file, we read the the yaml file from this function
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
        logging.error('YAML error: %s',e)
        raise
    except Exception as e:
        logging.error('Unexpected error: %s',e)
        raise

def load_data(data_url:str)->pd.DataFrame:
    try:
        df=pd.read_csv(data_url)
        logging.info('Data loaded from %s',data_url)
        return df
    except pd.errors.ParserError as e:
        logging.error('Failed to parse the CSV file: %s',e)
        raise
    except Exception as e:
        logging.error('Unexpected error occured while loading the data: %s',e)
        raise

def preprocess_data(df:pd.DataFrame)->pd.DataFrame:
    try:
        logging.info("pre-processing...")
        final_df=df[df['sentiment'].isin(['positive','negative'])].copy()
        final_df['sentiment']=final_df['sentiment'].map({'positive':1,'negative':0})
        logging.info('Data Preprocessing completed')
        return final_df
    except KeyError as e:
        logging.error('Missing column in the dataframe: %s',e)
        raise
    except Exception as e:
        logging.error('Unexpected error during pre-processing: %s',e)
        raise

def save_data(train_data:pd.DataFrame,test_data:pd.DataFrame,data_path:str)->None:
    try:
        raw_data_path=os.path.join(data_path,'raw')
        os.makedirs(raw_data_path,exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path,"train.csv"),index=False)
        test_data.to_csv(os.path.join(raw_data_path,"test.csv"),index=False)
        logging.debug("Train and test data saved to %s",raw_data_path)
    except Exception as e:
        logging.error('Unexpected error occured while saving the data: %s',e)
        raise

def main():
    try:
        params=load_params(params_path='params.yaml')
        test_size=params['data_ingestion']['test_size']

        bucket=os.getenv("S3_BUCKET_NAME")
        access_key=os.getenv("AWS_ACCESS_KEY_ID")
        secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")

        #test_size=0.2
        #input_path='notebooks/data.csv'
        output_dir="./data"

        s3=s3_connection.s3_operations(bucket,access_key,secret_access_key)
        df=s3.fetch_file_from_s3("IMDB Dataset.csv")


        final_df=preprocess_data(df)
        train_data,test_data=train_test_split(final_df,test_size=test_size,random_state=42,stratify=final_df['sentiment'])
        save_data(train_data,test_data,data_path=output_dir)
    except Exception as e:
        logging.error('Failed to complete the data ingestion process:  %s',e)
        print(f"Error : {e}")
        sys.exit(1)

if __name__=='__main__':
    main()