import gzip
import json
from pathlib import Path

import bson
from pymongo import MongoClient, TEXT

project = Path(__file__).resolve().parent.parent
folder = project / "database_copy"
manifest_file = folder / "manifest.json"
if not manifest_file.exists():
    raise SystemExit(f"Can't find {manifest_file}. Unzip BI_Assistant_share.zip first, and run this from the BI_Assistant folder.")

manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=5000)
try:
    client.admin.command("ping")
except Exception:
    raise SystemExit("Can't connect to MongoDB. Is MongoDB Community Server installed and running? "
                     "(Open MongoDB Compass and check you can connect to localhost:27017.)")
db = client[manifest["database"]]

print(f"Importing the database copy made on {manifest['created']}...")
for name, info in manifest["collections"].items():
    db[name].drop()
    batch, total = [], 0
    with gzip.open(folder / f"{name}.bson.gz", "rb") as f:
        for doc in bson.decode_file_iter(f):
            batch.append(doc)
            if len(batch) == 10_000:
                db[name].insert_many(batch)
                total += len(batch)
                batch = []
    if batch:
        db[name].insert_many(batch)
        total += len(batch)

    for idx in info["indexes"]:
        options = {k: v for k, v in idx.items() if k in ("unique", "sparse", "default_language", "language_override")}
        if "weights" in idx:
            keys = [(field, TEXT) for field in idx["weights"]]
            options["weights"] = idx["weights"]
        else:
            keys = [(field, direction) for field, direction in idx["key"]]
        db[name].create_index(keys, name=idx["name"], **options)

    ok = "OK" if total == info["rows"] else f"WARNING: expected {info['rows']:,}"
    print(f"  {name:<36} {total:>9,} rows, {len(info['indexes'])} indexes  {ok}")

check = list(db.sales_items.aggregate([{"$match": {"counts_as_sale": True}},
                                       {"$group": {"_id": None, "revenue": {"$sum": "$price"}}}]))
if check:
    print(f"\nCheck - total revenue: R$ {check[0]['revenue']:,.2f}  (should be R$ 13,494,400.74)")
print("Done! Open MongoDB Compass and refresh to see the bi_assistant database.")
