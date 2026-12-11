import csv
from pathlib import Path

import torch
from pymongo import MongoClient, UpdateOne
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TEST_MODE = False
BATCH_SIZE = 32

project = Path(__file__).parent.parent
cache_file = project / "data" / "sentiment_cache.csv"

client = MongoClient("mongodb://localhost:27017/")
reviews = client["bi_assistant"]["order_reviews"]

docs = list(reviews.find({}, {"review_comment_title_en": 1, "review_comment_message_en": 1}))

def review_text(d):
    parts = [d.get("review_comment_title_en"), d.get("review_comment_message_en")]
    parts = [p.strip() for p in parts if isinstance(p, str) and p.strip()]
    return ". ".join(parts) if parts else None

texts = sorted({t for t in map(review_text, docs) if t}, key=len)
print(f"{len(docs):,} reviews, {len(texts):,} unique English texts")
if not texts:
    raise SystemExit("No English text found - did translate_reviews.py finish?")

done = {}
if cache_file.exists():
    with open(cache_file, encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) == 4:
                done[row[0]] = tuple(float(x) for x in row[1:])
todo = [t for t in texts if t not in done]
if TEST_MODE:
    todo = todo[::max(1, len(todo) // 20)][:20]
print(f"Already scored: {len(done):,}   Left to do: {len(todo):,}")

if todo:
    print("Loading sentiment model (first time downloads ~500 MB)...")
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()

    labels = {name.lower(): i for i, name in model.config.id2label.items()}
    order = [labels["negative"], labels["neutral"], labels["positive"]]

    with open(cache_file, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for i in range(0, len(todo), BATCH_SIZE):
            batch = todo[i:i + BATCH_SIZE]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                probs = torch.softmax(model(**inputs).logits, dim=-1)[:, order].tolist()
            for text, p in zip(batch, probs):
                writer.writerow([text, *(round(x, 4) for x in p)])
                done[text] = tuple(p)
            f.flush()
            if (i // BATCH_SIZE) % 20 == 0:
                print(f"  {min(i + BATCH_SIZE, len(todo)):,} / {len(todo):,}")

def to_label(p):
    neg, neu, pos = p
    return ["negative", "neutral", "positive"][max(range(3), key=lambda k: p[k])], round(pos - neg, 4)

if TEST_MODE:
    print("\nTEST MODE - sample results:")
    for t in todo:
        label, score = to_label(done[t])
        print(f"  {label:>8} ({score:+.2f})  {t[:90]}")
    print("\nLooks sensible? Set TEST_MODE = False at the top and run again.")
    raise SystemExit

updates = []
for d in docs:
    t = review_text(d)
    label, score = to_label(done[t]) if t else (None, None)
    updates.append(UpdateOne({"_id": d["_id"]},
                             {"$set": {"sentiment_label": label, "sentiment_score": score}}))
result = reviews.bulk_write(updates)
print(f"\nDone! Updated {result.modified_count:,} reviews in MongoDB.")
