import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path("data/00_MODEL")
DEMO = Path("data/05_DEMO/data.csv")
LABELS = {0: "NEGATIVE", 2: "POSITIVE"}

# Load model and vectorizer
def load_model():
    model = joblib.load(MODEL_DIR / "review_sentiment.joblib")
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    return model, vectorizer

# Predict sentiment
def predict(texts, model, vectorizer):
    predictions = model.predict(vectorizer.transform(texts))
    return [LABELS[int(p)] for p in predictions]


def main() -> None:
    model, vectorizer = load_model()
# Vectorize reviews
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print(predict([text], model, vectorizer)[0])
        return
# Load demo dataset
    demo = pd.read_csv(DEMO, encoding="utf-8-sig").sample(n=5, random_state=42)
    for review, actual, predicted in zip(
        demo["review"], demo["sentiment"], predict(demo["review"], model, vectorizer)
    ):
        print(f"REVIEW: {review[:200]}...")
        print(f"ACTUAL: {LABELS[int(actual)]}")
        print(f"PREDICTED: {predicted}")
        print("-" * 80)


if __name__ == "__main__":
    main()