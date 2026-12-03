import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))


def main():
    try:
        from preprocessing_utility import preprocess_text

        samples = [
            "I didn't like this movie at all",
            "I can't recommend it, won't watch again",
            "I haven't watched the movie",
            "This movie was not good at all",
        ]
        for text in samples:
            print(f"{text!r}\n   -> {preprocess_text(text)!r}")
    except Exception as e:
        print(f"Test failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()