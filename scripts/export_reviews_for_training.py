from pathlib import Path

import pandas as pd
from pymongo import MongoClient

PROJECT = Path(__file__).resolve().parent.parent
OUT_FILE = PROJECT / "data" / "reviews_for_training.csv"

db = MongoClient("mongodb://localhost:27017/")["bi_assistant"]
rows = db.order_reviews.find(
    {"sentiment_label": {"$ne": None}, "review_comment_message_en": {"$nin": [None, ""]}},
    {"_id": 0, "review_id": 1, "review_score": 1, "review_comment_message_en": 1, "sentiment_label": 1},
)
df = pd.DataFrame(list(rows)).rename(columns={"review_comment_message_en": "text",
                                              "sentiment_label": "current_label"})
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"].str.len() > 0]

df = df.drop_duplicates("review_id")

df[["review_id", "review_score", "text", "current_label"]].to_csv(OUT_FILE, index=False)
print(f"Saved {len(df):,} reviews to {OUT_FILE}")
print(df["review_score"].value_counts().sort_index().to_string())
