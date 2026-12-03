import os
import sys
import pickle

ROOT_DIR=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT_DIR,"app"))

MODEL_PATH=os.path.join(ROOT_DIR,"models","model.pkl")
VECTORIZER_PATH=os.path.join(ROOT_DIR,"models","vectorizer.pkl")

def main():
    try:
        for path in (MODEL_PATH,VECTORIZER_PATH):
            if not os.path.exists(path):
                print(f"File not found: {path}")
                sys.exit(1)

        with open(MODEL_PATH,"rb") as f:
            model=pickle.load(f)
        with open(VECTORIZER_PATH,"rb") as f:
            vectorizer=pickle.load(f)
        print("Model and vectorizer loaded successfully.")

        from preprocessing_utility import preprocess_text

        samples={
            "This movie is fantastic,I loved every minute" : 1,
            "This movie was not good at all":0
        }
        for text,expected in samples.items():
            features=vectorizer.transform([preprocess_text(text)])
            pred=int(model.predict(features)[0])
            status="OK" if pred==expected else "CHECK"
            print(f"[{status}] predicted={pred} expected={expected} | {text}")

    except Exception as e:
        print(f"Error during load test: {e}")
        sys.exit(1)

if __name__=="__main__":
    main() 