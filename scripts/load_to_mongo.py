import pandas as pd
from pymongo import MongoClient
from pathlib import Path

client = MongoClient("mongodb://localhost:27017/")
db = client["bi_assistant"]

data_folder = Path(__file__).parent.parent / "data" / "raw"

for csv_file in data_folder.glob("*.csv"):
    name = csv_file.stem.replace("olist_", "").replace("_dataset", "")
    print(f"Loading {csv_file.name} -> collection '{name}' ...")

    df = pd.read_csv(csv_file)

    for col in df.columns:
        if "date" in col or "timestamp" in col:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    df = df.astype(object).where(df.notna(), None)

    db[name].drop()
    db[name].insert_many(df.to_dict("records"))
    print(f"   done: {len(df):,} rows")

print("\nAll collections:", db.list_collection_names())
