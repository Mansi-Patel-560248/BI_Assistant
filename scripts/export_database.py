import gzip
import json
import shutil
from datetime import datetime
from pathlib import Path

import bson
from pymongo import MongoClient

PROJECT = Path(__file__).resolve().parent.parent
FOLDER = PROJECT / "database_copy"
SKIP = {"chat_sessions", "answer_cache", "geolocation"}
INDEX_OPTIONS = ("unique", "sparse", "default_language", "language_override", "weights")


def index_list(collection):
    indexes = []
    for name, info in collection.index_information().items():
        if name == "_id_":
            continue
        entry = {"name": name, "key": [[field, direction] for field, direction in info["key"]]}
        entry.update({k: info[k] for k in INDEX_OPTIONS if k in info})
        indexes.append(entry)
    return indexes


client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=5000)
try:
    client.admin.command("ping")
except Exception:
    raise SystemExit("Cannot connect to MongoDB. Please start MongoDB and try again.")
db = client["bi_assistant"]

if db.order_reviews.count_documents({"sentiment_label_adapted": {"$ne": None}}) == 0:
    print("Warning: no adapted sentiment labels found. Run notebook 06 first if they are needed.")

if FOLDER.exists():
    shutil.rmtree(FOLDER)
FOLDER.mkdir()

manifest = {"database": "bi_assistant", "created": datetime.now().isoformat(timespec="seconds"), "collections": {}}
for name in sorted(set(db.list_collection_names()) - SKIP):
    rows = 0
    with gzip.open(FOLDER / f"{name}.bson.gz", "wb") as f:
        for document in db[name].find({}, batch_size=5000):
            f.write(bson.encode(document))
            rows += 1
    manifest["collections"][name] = {"rows": rows, "indexes": index_list(db[name])}
    print(f"  {name:<36} {rows:>9,} rows")

(FOLDER / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
size = sum(f.stat().st_size for f in FOLDER.iterdir()) / 1_000_000
print(f"\nDone. Saved {len(manifest['collections'])} collections to {FOLDER} ({size:.1f} MB).")
