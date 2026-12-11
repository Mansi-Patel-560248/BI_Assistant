import pandas as pd
from pymongo import ASCENDING, MongoClient, UpdateOne

db = MongoClient("mongodb://localhost:27017/")["bi_assistant"]

def load(name, fields=None):
    projection = {"_id": 0}
    if fields:
        projection = {f: 1 for f in fields} | {"_id": 0}
    df = pd.DataFrame(list(db[name].find({}, projection)))
    for col in df.columns:
        if "date" in col or "timestamp" in col or col.endswith("_at"):
            df[col] = pd.to_datetime(df[col])
    return df

def to_records(df):
    return df.astype(object).where(df.notna(), None).to_dict("records")

def save_collection(name, df):
    db[name].drop()
    records = to_records(df)
    for i in range(0, len(records), 20_000):
        db[name].insert_many(records[i:i + 20_000])
    print(f"  {name}: {len(records):,} rows")

text_dates = list(db.orders.find({"order_approved_at": {"$type": "string"}}, {"_id": 1, "order_approved_at": 1}))
if text_dates:
    print(f"0. Converting order_approved_at to real dates ({len(text_dates):,} orders)...")
    db.orders.bulk_write([
        UpdateOne({"_id": d["_id"]}, {"$set": {"order_approved_at": pd.to_datetime(d["order_approved_at"]).to_pydatetime()}})
        for d in text_dates
    ])

print("Loading tables...")
orders = load("orders")
items = load("order_items")
customers = load("customers")
products = load("products", ["product_id", "product_category_name"])
translation = load("product_category_name_translation")
sellers = load("sellers")
payments = load("order_payments")
reviews = load("order_reviews", ["order_id", "review_score"])

print("1. Adding English category names to products...")
english = dict(zip(translation["product_category_name"], translation["product_category_name_english"]))
products["category"] = products["product_category_name"].map(english).fillna("unknown")
db.products.create_index("product_id")
db.products.bulk_write([
    UpdateOne({"product_id": pid}, {"$set": {"product_category_name_english": cat}})
    for pid, cat in zip(products["product_id"], products["category"])
])

print("2. Building orders_enriched...")
o = orders.merge(customers, on="customer_id", how="left")
o["purchase_year"] = o["order_purchase_timestamp"].dt.year
o["purchase_month"] = o["order_purchase_timestamp"].dt.strftime("%Y-%m")
o["counts_as_sale"] = ~o["order_status"].isin(["canceled", "unavailable"])

delivered = (o["order_status"] == "delivered") & o["order_delivered_customer_date"].notna() \
            & o["order_estimated_delivery_date"].notna()
o["delivery_days"] = (o["order_delivered_customer_date"] - o["order_purchase_timestamp"]).dt.days.where(delivered).astype("Int64")
o["is_late"] = (o["order_delivered_customer_date"] > o["order_estimated_delivery_date"]).where(delivered)

items_cat = items.merge(products[["product_id", "category"]], on="product_id", how="left")
per_order = items_cat.sort_values(["order_id", "order_item_id"]).groupby("order_id").agg(
    item_count=("order_item_id", "count"),
    order_revenue=("price", "sum"),
    order_freight=("freight_value", "sum"),
    seller_count=("seller_id", "nunique"),
    main_category=("category", "first"),
).reset_index()
o = o.merge(per_order, on="order_id", how="left")
o["item_count"] = o["item_count"].fillna(0).astype(int)
o["seller_count"] = o["seller_count"].astype("Int64")

pay = payments.groupby("order_id").agg(
    payment_total=("payment_value", "sum"),
    payment_types=("payment_type", lambda s: sorted(set(s))),
    max_installments=("payment_installments", "max"),
).reset_index()
o = o.merge(pay, on="order_id", how="left")
o["max_installments"] = o["max_installments"].astype("Int64")

o = o.merge(reviews.groupby("order_id")["review_score"].mean().rename("review_score").reset_index(),
            on="order_id", how="left")

o = o.rename(columns={
    "order_purchase_timestamp": "purchase_date", "order_approved_at": "approved_date",
    "order_delivered_carrier_date": "handed_to_carrier_date",
    "order_delivered_customer_date": "delivered_date", "order_estimated_delivery_date": "estimated_delivery_date",
    "customer_zip_code_prefix": "customer_zip_prefix",
})
save_collection("orders_enriched", o)

print("3. Building sales_items...")
s = items_cat.merge(sellers, on="seller_id", how="left").merge(
    o[["order_id", "order_status", "counts_as_sale", "purchase_date", "purchase_year", "purchase_month",
       "customer_unique_id", "customer_state", "customer_city", "handed_to_carrier_date",
       "delivered_date", "delivery_days", "is_late"]],
    on="order_id", how="left")
s["handed_to_carrier_on_time"] = (s["handed_to_carrier_date"] <= s["shipping_limit_date"]).where(
    s["handed_to_carrier_date"].notna())
s = s.rename(columns={"seller_zip_code_prefix": "seller_zip_prefix"})
save_collection("sales_items", s)

print("4. Adding order details to order_reviews...")
info = o.set_index("order_id")[["order_status", "customer_state", "main_category", "is_late",
                                "delivery_days", "purchase_month"]]
info = info.astype(object).where(info.notna(), None)
review_ids = [d["_id"] for d in db.order_reviews.find({}, {"_id": 1, "order_id": 1})]
order_of = {d["_id"]: d["order_id"] for d in db.order_reviews.find({}, {"_id": 1, "order_id": 1})}
updates = []
for rid in review_ids:
    oid = order_of[rid]
    if oid in info.index:
        updates.append(UpdateOne({"_id": rid}, {"$set": info.loc[oid].to_dict()}))
for i in range(0, len(updates), 20_000):
    db.order_reviews.bulk_write(updates[i:i + 20_000])
print(f"  order_reviews: {len(updates):,} reviews updated")

print("5. Creating indexes...")
indexes = {
    "orders": ["order_id", "customer_id", "order_status", "order_purchase_timestamp"],
    "order_items": ["order_id", "product_id", "seller_id"],
    "order_payments": ["order_id", "payment_type"],
    "order_reviews": ["order_id", "review_id", "review_score", "sentiment_label", "is_suspicious", "main_category"],
    "customers": ["customer_id", "customer_unique_id", "customer_state"],
    "products": ["product_id", "product_category_name", "product_category_name_english"],
    "sellers": ["seller_id", "seller_state"],
    "orders_enriched": ["order_id", "customer_unique_id", "customer_state", "order_status", "purchase_date",
                        "purchase_month", "main_category", "is_late"],
    "sales_items": ["order_id", "product_id", "seller_id", "category", "customer_state", "seller_state",
                    "purchase_date", "purchase_month", "counts_as_sale"],
}
for name, fields in indexes.items():
    for field in fields:
        db[name].create_index([(field, ASCENDING)])
print(f"  {sum(len(f) for f in indexes.values())} indexes ready")

check = list(db.sales_items.aggregate([{"$match": {"counts_as_sale": True}},
                                       {"$group": {"_id": None, "revenue": {"$sum": "$price"}}}]))
print(f"\nCheck - total revenue from sales_items: R$ {check[0]['revenue']:,.2f}  (should be R$ 13,494,400.74)")
print("Done! The database is ready for the chatbot.")
