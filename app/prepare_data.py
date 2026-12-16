from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split

RAW = Path("data/01_RAW/IMDBDataset.csv")
CLEANED = Path("data/02_CLEANED/data.csv")
TRAINING = Path("data/03_TRAINING/data.csv")
VALIDATION = Path("data/04_VALIDATION/data.csv")
DEMO = Path("data/05_DEMO/data.csv")


def main() -> None:
    for path in (CLEANED, TRAINING, VALIDATION, DEMO):
        path.parent.mkdir(parents=True, exist_ok=True)

# INPUT RAW

    raw = pd.read_csv(RAW, encoding="utf-8-sig")[["review", "sentiment"]]
    raw = raw.drop_duplicates()

# Remove HTML tags

    raw["review"] = raw["review"].apply(
        lambda x: BeautifulSoup(str(x), "html.parser").get_text()
    )

# Map sentiment labels to numeric values

    raw["sentiment"] = raw["sentiment"].map({"negative": 0, "positive": 2})
    raw.to_csv(CLEANED, index=False, encoding="utf-8-sig")

    cleaned = pd.read_csv(CLEANED, encoding="utf-8-sig")

# Take only random 75% of sentiment 0 (negative) AND 2 (positive)

    cleaned = cleaned[cleaned["sentiment"].isin([0, 2])]
    negative = cleaned[cleaned["sentiment"] == 0]
    positive = cleaned[cleaned["sentiment"] == 2]
    n = min(len(negative), len(positive))
    cleaned = pd.concat([
        negative.sample(n=n, random_state=42),
        positive.sample(n=n, random_state=42),
    ]).sample(frac=1, random_state=42) # Shuffle dataset

# Split 75% TRAINING and 25% remaining

    training, remaining = train_test_split(
        cleaned, test_size=0.25, random_state=42, stratify=cleaned["sentiment"]
    )
# Split remaining into 24% VALIDATION and 1% DEMO
    validation, demo = train_test_split(
        remaining, test_size=0.04, random_state=42, stratify=remaining["sentiment"]
    )
# -> ./data/03_TRAINING/data.csv
    training.to_csv(TRAINING, index=False, encoding="utf-8-sig")
# -> ./data/04_VALIDATION/data.csv
    validation.to_csv(VALIDATION, index=False, encoding="utf-8-sig")
# -> ./data/05_DEMO/data.csv
    demo.to_csv(DEMO, index=False, encoding="utf-8-sig")

# SUMMARY

    total = len(cleaned)
    for name, frame in [("TRAINING", training), ("VALIDATION", validation), ("DEMO", demo)]:
        print(f"{name}: {len(frame)} ({len(frame) / total * 100:.2f}%)")


if __name__ == "__main__":
    main()