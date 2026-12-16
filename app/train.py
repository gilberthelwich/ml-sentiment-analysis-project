from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score

TRAINING = Path("data/03_TRAINING/data.csv")
VALIDATION = Path("data/04_VALIDATION/data.csv")
MODEL_DIR = Path("data/00_MODEL")
MODEL_PATH = MODEL_DIR / "review_sentiment.joblib"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.joblib"


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(TRAINING, encoding="utf-8-sig")
    # Vectorize text
    vectorizer = TfidfVectorizer(
        max_features=None,
        lowercase=True,
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.95,
        strip_accents="unicode",
    )
    # Create FEATURE
    X = vectorizer.fit_transform(dataset["review"])
    # Create LABEL
    y = dataset["sentiment"]

    # Initalize
    model = Perceptron(random_state=42)
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Trained on {len(dataset)} reviews, vocabulary: {len(vectorizer.vocabulary_)}")

    validation = pd.read_csv(VALIDATION, encoding="utf-8-sig")
    # Predict sentiment
    predictions = model.predict(vectorizer.transform(validation["review"]))
    # -> VALIDATION RESULTS
    accuracy = accuracy_score(validation["sentiment"], predictions)
    print(f"Validation accuracy: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()