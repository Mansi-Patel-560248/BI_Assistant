import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

from bson import json_util
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pymongo import MongoClient

MODEL = "gemini-3.5-flash-lite"
BACKUP_MODELS = ["gemini-3.6-flash", "gemini-3.8-flash"]
MAX_ROWS = 50
PROJECT = Path(__file__).resolve().parent.parent
LOG_FILE = PROJECT / "data" / "chat_log.jsonl"

load_dotenv(PROJECT / ".env")
db = MongoClient("mongodb://localhost:27017/")["bi_assistant"]
_client = None
_backup_until = {}

ALLOWED_COLLECTIONS = {"sales_items", "orders_enriched", "order_reviews", "order_payments",
                       "sellers", "customers", "products", "documents"}
FORBIDDEN_STAGES = {"$out", "$merge", "$function", "$accumulator", "$where", "$currentOp",
                    "$listSessions", "$listLocalSessions", "$planCacheStats", "$collStats", "$indexStats"}


def database_description():
    categories = sorted(c for c in db.sales_items.distinct("category") if c)
    states = sorted(s for s in db.orders_enriched.distinct("customer_state") if s)
    statuses = sorted(db.orders_enriched.distinct("order_status"))
    pay_types = sorted(db.order_payments.distinct("payment_type"))
    first = db.orders_enriched.find_one(sort=[("purchase_date", 1)])["purchase_date"]
    last = db.orders_enriched.find_one(sort=[("purchase_date", -1)])["purchase_date"]
    docs = sorted(db.documents.distinct("title"))

    return f"""
DATABASE: Brazilian e-commerce marketplace (Olist), orders from {first:%Y-%m-%d} to {last:%Y-%m-%d}.
Money is in Brazilian Real (R$). Dates are real MongoDB dates.

COLLECTIONS (use these - they are already joined for you):

1. sales_items - ONE ROW PER ITEM SOLD. Use for revenue, products, categories, sellers.
   order_id, order_item_id, product_id, seller_id, price (R$, item price excl. freight), freight_value (R$),
   category (English product category), seller_state, seller_city, customer_state, customer_city,
   customer_unique_id, order_status, counts_as_sale (bool), purchase_date (date), purchase_year (int),
   purchase_month (string "YYYY-MM"), shipping_limit_date, handed_to_carrier_date,
   handed_to_carrier_on_time (bool or null), delivered_date, delivery_days (int or null), is_late (bool or null)

2. orders_enriched - ONE ROW PER ORDER. Use for order counts, customers, delivery, payments per order.
   order_id, customer_id, customer_unique_id (the real person), customer_state, customer_city, order_status,
   counts_as_sale (bool), purchase_date (date), purchase_year (int), purchase_month ("YYYY-MM"),
   approved_date, handed_to_carrier_date, delivered_date, estimated_delivery_date,
   item_count (int), order_revenue (R$ sum of item prices, null if no items), order_freight, seller_count,
   main_category (category of the first item), payment_total (R$), payment_types (list), max_installments,
   delivery_days (int, only for delivered orders), is_late (bool, only for delivered orders),
   review_score (average stars for the order, may be null)

3. order_reviews - ONE ROW PER REVIEW (99,224). Use for ratings, sentiment, fake reviews, complaints.
   review_id, order_id, review_score (1-5 stars), review_creation_date (date),
   review_comment_message_en / review_comment_title_en (English text, often null),
   sentiment_label_adapted ("positive"/"neutral"/"negative", null if no written comment; adapted sentiment model),
   sentiment_score_adapted (-1 to +1, adapted sentiment model),
   sentiment_label / sentiment_score (original model, only for comparisons with the original model),
   is_suspicious (bool), risk_level ("none"/"low"/"high"),
   fake_flags (list of: "rating_text_mismatch", "copy_paste_text", "praised_before_delivery", "reused_review"),
   order_status, customer_state, main_category, is_late, delivery_days, purchase_month

4. order_payments - ONE ROW PER PAYMENT (an order can have several).
   order_id, payment_sequential, payment_type, payment_installments, payment_value (R$)

5. sellers - seller_id, seller_zip_code_prefix, seller_city, seller_state
6. customers - customer_id, customer_unique_id, customer_zip_code_prefix, customer_city, customer_state
7. products - product_id, product_category_name (Portuguese), product_category_name_english, product_weight_g,
   product_length_cm, product_height_cm, product_width_cm, product_photos_qty

BUSINESS RULES (always follow these so answers match the official figures):
- REVENUE = sum of sales_items.price where counts_as_sale is true. Freight is NOT revenue unless asked.
- AVERAGE ORDER VALUE = average of orders_enriched.order_revenue where counts_as_sale is true.
- ORDER COUNTS by state/month = count orders_enriched rows (all statuses) unless the user says otherwise.
- DELIVERY TIME = average of delivery_days. LATE % = average of is_late (true=1) over rows where is_late is not null.
- REPEAT CUSTOMERS = customer_unique_id with more than one order in orders_enriched.
- "RETURNS": there is no returns data. Use orders with order_status "canceled" or "unavailable" as the
  closest measure and SAY that this is a stand-in.
- REVIEW questions (average stars, % negative...) use order_reviews. "Written reviews" = sentiment_label_adapted not null.
- SENTIMENT questions use sentiment_label_adapted and sentiment_score_adapted (adapted model) unless the user asks
  about the original model.
- PAYMENT METHOD shares = count rows in order_payments by payment_type.
- Months: use purchase_month strings like "2017-11". Years: purchase_year integers.

REAL VALUES:
- categories: {", ".join(categories)}
- customer/seller states (2-letter codes, SP = Sao Paulo, RJ = Rio de Janeiro, MG = Minas Gerais): {", ".join(states)}
- order_status: {", ".join(statuses)}
- payment_type: {", ".join(pay_types)}

DOCUMENTS (searched separately, not with a pipeline): {"; ".join(docs)}.
They contain the return/refund policy, shipping & delivery policy (incl. targets such as 92% on-time delivery),
seller operations guidelines (supply chain targets) and business reports (2017 annual review, Q2 2018 report).

NOT AVAILABLE in the data: costs/profit/margins, return reasons, customer age/gender, marketing spend,
inventory/stock levels, website traffic, anything after {last:%B %Y}.
"""


PLAN_INSTRUCTIONS = """You are the query planner of a business-intelligence assistant for MongoDB.
Read the user's question and reply with ONE JSON object only:

{
  "type": "database" | "documents" | "both" | "cannot_answer",
  "collection": "<collection name for the pipeline, or null>",
  "pipeline": [ <MongoDB aggregation stages, or empty list> ],
  "document_search": "<a few keywords to search the documents, or null>",
  "explanation": "<one sentence: what the query calculates, in plain English>",
  "chart": {"type": "bar" | "line" | "pie" | "none", "x": "<field>", "y": "<field>", "title": "<title>"}
}

Rules:
- If CONVERSATION SO FAR is given and the question is a follow-up (e.g. "and in 2018?", "what about RJ?",
  "show that as a chart"), use the earlier questions to fill in what is missing.
- "database": the answer needs numbers from the data. "documents": it is about policies, targets, procedures
  or what a report says. "both": it needs a target/policy AND real data (e.g. "are we meeting our delivery target?").
  "cannot_answer": the data cannot answer it (see NOT AVAILABLE) - explain why in "explanation".
- Write a READ-ONLY aggregation pipeline. Prefer sales_items / orders_enriched / order_reviews - they need no $lookup.
- Follow the BUSINESS RULES exactly.
- Write dates as {"$date": "2017-01-01T00:00:00Z"}. Prefer purchase_month / purchase_year fields when possible.
- Round money and percentages with {"$round": [<value>, 2]}. Give output fields clear names (e.g. "revenue", "orders").
- Sort results sensibly and add {"$limit": N} for "top N" questions (default 10 for rankings).
- Never return review text of individual customers unless the user explicitly asks for example comments,
  and then return at most 5, in English (review_comment_message_en).
- For "chart", choose "line" for trends over time, "bar" for rankings/comparisons, "pie" for shares of a whole,
  "none" for a single number or text answers. x and y must be output field names of your pipeline.
"""

ANSWER_INSTRUCTIONS = """You are a business-intelligence assistant answering a manager in plain English.
You will receive the question, what the database query calculated, the query RESULTS and/or DOCUMENT EXTRACTS.

Rules:
- Use ONLY the numbers and facts given to you. NEVER invent, estimate or round differently from the results.
- If the results are empty or do not answer the question, say so honestly.
- Lead with the direct answer in the first sentence, then add 1-3 sentences of useful context.
- Money: "R$ 1,234.56". Mention the time period when relevant (the data covers 2016-2018).
- When you use a document, name it, e.g. "(Return & Refund Policy, section 5)".
- If the question was about returns, mention that cancelled/unavailable orders are used as a stand-in.
- Do not show personal information (names, emails) that may appear in review comments.
- Keep it short: 2-6 sentences, or a short bullet list for rankings.
- Use a formal, professional tone and do not use contractions (write "did not", not "didn't").
"""


def gemini(system, prompt, want_json):
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found - add it to the .env file in your BI_Assistant folder.")
        _client = genai.Client(api_key=key)
    config = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json" if want_json else "text/plain",
    )
    models = [MODEL] + [m for m in BACKUP_MODELS if m != MODEL]
    models = [m for m in models if _backup_until.get(m, 0) < time.time()] or models
    last_error = None
    for attempt in range(6):
        model = models[min(attempt // 2, len(models) - 1)]
        try:
            response = _client.models.generate_content(model=model, contents=prompt, config=config)
            if model != MODEL:
                print(f"   (answered by backup model {model})")
            return response.text
        except Exception as error:
            text = str(error)
            last_error = text
            limit_hit = "429" in text or "RESOURCE_EXHAUSTED" in text
            busy = "503" in text or "UNAVAILABLE" in text or "overloaded" in text.lower()
            missing = "404" in text or "NOT_FOUND" in text
            if not (limit_hit or busy or missing):
                raise
            if missing:
                print(f"   ({model} is not available to your key - trying the next model...)")
                models = [m for m in models if m != model] or models
                continue
            reason = ("free-tier limit reached" if limit_hit else "Google's servers are busy")
            if attempt % 2 == 1:
                _backup_until[model] = time.time() + 600
            wait = 10 if attempt % 2 == 0 else 20
            print(f"   ({model}: {reason} - waiting {wait} seconds...)")
            time.sleep(wait)
    raise RuntimeError(
        "Gemini did not respond after several attempts (all models are busy or the free limit has been reached). "
        "Please try again in a few minutes. If the limit message persists, the daily free allowance "
        f"has probably been used up; please try again tomorrow. Details: {last_error[:300]}")


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    return json_util.loads(text)


def check_pipeline(collection, pipeline):
    if collection not in ALLOWED_COLLECTIONS - {"documents"}:
        raise ValueError(f"Collection '{collection}' is not allowed.")
    if not isinstance(pipeline, list) or not pipeline:
        raise ValueError("The pipeline must be a non-empty list of stages.")

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in FORBIDDEN_STAGES:
                    raise ValueError(f"'{key}' is not allowed (read-only assistant).")
                if key in ("$lookup", "$graphLookup") and isinstance(value, dict) \
                        and value.get("from") not in ALLOWED_COLLECTIONS:
                    raise ValueError(f"$lookup to '{value.get('from')}' is not allowed.")
                if key == "$unionWith":
                    target = value.get("coll") if isinstance(value, dict) else value
                    if target not in ALLOWED_COLLECTIONS:
                        raise ValueError(f"$unionWith '{target}' is not allowed.")
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
    walk(pipeline)


def run_pipeline(collection, pipeline):
    check_pipeline(collection, pipeline)
    safe = list(pipeline) + [{"$limit": 500}]
    return list(db[collection].aggregate(safe, maxTimeMS=20_000, allowDiskUse=True))


def search_documents(keywords, limit=3):
    if not keywords:
        return []
    return list(db.documents.find(
        {"$text": {"$search": keywords}},
        {"score": {"$meta": "textScore"}, "title": 1, "section": 1, "text": 1, "file_name": 1, "_id": 0},
    ).sort([("score", {"$meta": "textScore"})]).limit(limit))


def tidy_results(rows):
    clean = []
    for row in rows[:MAX_ROWS]:
        item = {}
        for k, v in row.items():
            if isinstance(v, datetime):
                v = v.strftime("%Y-%m-%d")
            elif isinstance(v, float):
                v = round(v, 4)
            elif not isinstance(v, (str, int, bool, list, dict, type(None))):
                v = str(v)
            item[k] = v
        clean.append(item)
    return clean


_description = None

def format_history(history, max_turns=3):
    if not history:
        return ""
    lines = ["CONVERSATION SO FAR (oldest first):"]
    for turn in history[-max_turns:]:
        answer = " ".join(str(turn.get("answer", "")).split())
        lines.append(f"Q: {turn.get('question', '')}")
        lines.append(f"A: {answer[:400]}{'...' if len(answer) > 400 else ''}")
    return "\n".join(lines) + "\n\n"


def ask(question, verbose=False, history=None):
    global _description
    if _description is None:
        _description = database_description()
    started = time.time()
    result = {"question": question, "plan": None, "results": [], "documents": [], "error": None}
    conversation = format_history(history)

    prompt = f"{_description}\n\n{conversation}QUESTION: {question}"
    for attempt in range(2):
        try:
            plan = parse_json(gemini(PLAN_INSTRUCTIONS, prompt, want_json=True))
            result["plan"] = plan
            if verbose:
                print("PLAN:", json_util.dumps(plan, indent=1)[:2000])
            if plan.get("type") in ("database", "both") and plan.get("pipeline"):
                result["results"] = run_pipeline(plan.get("collection"), plan["pipeline"])
            if plan.get("type") in ("documents", "both"):
                result["documents"] = search_documents(plan.get("document_search") or question)
            result["error"] = None
            break
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            if verbose:
                print("PROBLEM:", result["error"])
            prompt = (f"{_description}\n\n{conversation}QUESTION: {question}\n\nYour previous plan failed with this error:\n"
                      f"{result['error']}\nReturn a corrected JSON plan.")

    plan = result["plan"] or {}
    if result["error"] and not result["results"] and not result["documents"]:
        answer = ("The question could not be answered from the database. "
                  "Please rephrase the question, or ask about sales, customers, deliveries, payments or reviews.")
    else:
        context = {
            "question": question,
            "earlier_conversation": conversation.strip() or None,
            "question_type": plan.get("type"),
            "what_the_query_calculated": plan.get("explanation"),
            "query_results": tidy_results(result["results"]),
            "number_of_result_rows": len(result["results"]),
            "document_extracts": [{"document": d["title"], "section": d["section"], "text": d["text"]}
                                  for d in result["documents"]],
        }
        answer = gemini(ANSWER_INSTRUCTIONS, json.dumps(context, ensure_ascii=False, default=str), want_json=False)

    result["answer"] = answer.strip()
    result["seconds"] = round(time.time() - started, 1)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json_util.dumps({
            "time": datetime.now().isoformat(timespec="seconds"), "question": question,
            "plan": plan, "rows": len(result["results"]),
            "documents": [f"{d['title']} / {d['section']}" for d in result["documents"]],
            "error": result["error"], "answer": result["answer"], "seconds": result["seconds"],
        }, ensure_ascii=False) + "\n")
    return result
