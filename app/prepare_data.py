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

    raw = pd.read_csv(RAW, encoding="utf-8-sig")[["review", "sentiment"]]
    raw = raw.drop_duplicates()
    raw["review"] = raw["review"].apply(
        lambda x: BeautifulSoup(str(x), "html.parser").get_text()
    )
    raw["sentiment"] = raw["sentiment"].map({"negative": 0, "positive": 2})
    raw.to_csv(CLEANED, index=False, encoding="utf-8-sig")

    cleaned = pd.read_csv(CLEANED, encoding="utf-8-sig")
    cleaned = cleaned[cleaned["sentiment"].isin([0, 2])]
    negative = cleaned[cleaned["sentiment"] == 0]
    positive = cleaned[cleaned["sentiment"] == 2]
    n = min(len(negative), len(positive))
    cleaned = pd.concat([
        negative.sample(n=n, random_state=42),
        positive.sample(n=n, random_state=42),
    ]).sample(frac=1, random_state=42)

    training, remaining = train_test_split(
        cleaned, test_size=0.25, random_state=42, stratify=cleaned["sentiment"]
    )
    validation, demo = train_test_split(
        remaining, test_size=0.04, random_state=42, stratify=remaining["sentiment"]
    )

    training.to_csv(TRAINING, index=False, encoding="utf-8-sig")
    validation.to_csv(VALIDATION, index=False, encoding="utf-8-sig")
    demo.to_csv(DEMO, index=False, encoding="utf-8-sig")

    total = len(cleaned)
    for name, frame in [("TRAINING", training), ("VALIDATION", validation), ("DEMO", demo)]:
        print(f"{name}: {len(frame)} ({len(frame) / total * 100:.2f}%)")


if __name__ == "__main__":
    main()