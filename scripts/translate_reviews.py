import csv
import re
from pathlib import Path

import torch
from pymongo import MongoClient, UpdateOne
from transformers import MarianMTModel, MarianTokenizer

TEST_MODE = False
BATCH_SIZE = 32

project = Path(__file__).parent.parent
cache_file = project / "data" / "translations_cache.csv"

client = MongoClient("mongodb://localhost:27017/")
reviews = client["bi_assistant"]["order_reviews"]

def clean(text):
    return re.sub(r"\s+", " ", text).strip() if isinstance(text, str) else None

docs = list(reviews.find({}, {"review_comment_title": 1, "review_comment_message": 1}))

texts = set()
for d in docs:
    for field in ("review_comment_title", "review_comment_message"):
        t = clean(d.get(field))
        if t:
            texts.add(t)
texts = sorted(texts)
print(f"{len(docs):,} reviews, {len(texts):,} unique texts to translate")

done = {}
if cache_file.exists():
    with open(cache_file, encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) == 2:
                done[row[0]] = row[1]
todo = [t for t in texts if t not in done]
if TEST_MODE:
    todo = todo[:20]
print(f"Already translated: {len(done):,}   Left to do: {len(todo):,}")

if todo:
    print("Loading translation model (first time downloads ~300 MB)...")
    model_name = "Helsinki-NLP/opus-mt-ROMANCE-en"
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    model.eval()

    with open(cache_file, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for i in range(0, len(todo), BATCH_SIZE):
            batch = todo[i:i + BATCH_SIZE]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=256)
            english = tokenizer.batch_decode(outputs, skip_special_tokens=True)

            for pt, en in zip(batch, english):
                writer.writerow([pt, en])
                done[pt] = en
            f.flush()
            print(f"  {min(i + BATCH_SIZE, len(todo)):,} / {len(todo):,}")

if TEST_MODE:
    print("\nTEST MODE - sample translations:")
    for pt in todo[:10]:
        print(f"  PT: {pt}\n  EN: {done[pt]}\n")
    print("Looks good? Set TEST_MODE = False at the top and run again.")
    raise SystemExit

updates = []
for d in docs:
    title = clean(d.get("review_comment_title"))
    message = clean(d.get("review_comment_message"))
    updates.append(UpdateOne({"_id": d["_id"]}, {"$set": {
        "review_comment_title_en": done.get(title) if title else None,
        "review_comment_message_en": done.get(message) if message else None,
    }}))
result = reviews.bulk_write(updates)
print(f"\nDone! Updated {result.modified_count:,} reviews in MongoDB.")
