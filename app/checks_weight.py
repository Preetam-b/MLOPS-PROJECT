import os
import pickle

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(ROOT_DIR, "models", "vectorizer.pkl")


def main():
    try:
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer = pickle.load(f)
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)

        vocab = vectorizer.vocabulary_
        print(f"Vocabulary size: {len(vocab)}")

        for word in ["not", "no", "nor", "good", "bad", "great", "waste"]:
            idx = vocab.get(word)
            if idx is None:
                print(f"{word:6} -> not in vocabulary")
            else:
                print(f"{word:6} -> weight {model.coef_[0][idx]:+.3f}")

    except Exception as e:
        print(f"Check failed: {e}")


if __name__ == "__main__":
    main()