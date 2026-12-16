import re
import pandas as pd
# Tie-break: the validation set has only classes 0 and 2, balanced 50/50,
# so a tie is resolved to a fixed class (positive).
TIE_LABEL = 2

# 1. Load the dataset (e.g., from 04_VALIDATION or 01_RAW/imdb)
df = pd.read_csv("./data/04_VALIDATION/data.csv", encoding="utf-8-sig")

# Remove unnecessary index columns (e.g., ,Unnamed: 0)
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# 2. Keyword dictionaries (word stems and phrases for English movie reviews)
positive_words = [
    r"great\w*", r"good", r"amazing\w*", r"brilliant\w*", r"masterpiece\w*",
    r"recommend\w*", r"engaging", r"gripping", r"atmospheric", r"moving",
    r"touching", r"funny", r"hilarious", r"superb\w*", r"excellent\w*",
    r"outstanding", r"worth watching", r"beautiful\w*", r"stunning\w*", r"interesting\w*"
]

negative_words = [
    r"weak\w*", r"boring", r"bored", r"hopeless\w*", r"tragic\w*",
    r"trash", r"garbage", r"disappoint\w*", r"waste of time", r"poor\w*",
    r"terrible\w*", r"awful\w*", r"nightmare\w*", r"cring\w*", r"predictable",
    r"artificial\w*", r"fake", r"not recommend\w*", r"dull", r"shallow"
]

# Compile regular expressions (case-insensitive, \b denotes word boundaries)
pos_pattern = re.compile(r"\b(?:" + "|".join(positive_words) + r")\b", re.IGNORECASE)
neg_pattern = re.compile(r"\b(?:" + "|".join(negative_words) + r")\b", re.IGNORECASE)

# 3. Function to analyze a single row/review (returns score and label: 0, 1, or 2)
def analyze_sentiment(text):
    if not isinstance(text, str):
        return 0, TIE_LABEL  # Missing or non-string text -> tie-break label
    
    pos_count = len(pos_pattern.findall(text))
    neg_count = len(neg_pattern.findall(text))
    score = pos_count - neg_count
    
    if score > 0:
        label = 2  # positive
    elif score < 0:
        label = 0  # negative
    else:
        label = TIE_LABEL  # score == 0 -> tie-break label
        
    return score, label

# 4. Apply the function row by row
results = df["review"].apply(analyze_sentiment)
df["score"] = [res[0] for res in results]
df["predicted_sentiment"] = [res[1] for res in results]

# Reorder columns: review -> score -> prediction -> ground truth sentiment at the end
df = df[["review", "score", "predicted_sentiment", "sentiment"]]

# Preview the first 10 rows
print(df.head(10))

# Calculate accuracy on labelled reviews (excluding -1)
labelled = df[df["sentiment"] != -1]
if not labelled.empty:
    accuracy = (labelled["predicted_sentiment"] == labelled["sentiment"]).mean() * 100
    print(f"\nBaseline Accuracy on labelled set: {accuracy:.2f}%")

    ties = (labelled["score"] == 0).sum()
    print(f"Ties resolved to class {TIE_LABEL}: {ties} of {len(labelled)} ({ties / len(labelled) * 100:.1f}%)")

# Save the results to a new CSV file
# df.to_csv("./data/04_VALIDATION/data_scored.csv", index=False, encoding="utf-8-sig")