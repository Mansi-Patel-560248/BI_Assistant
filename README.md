# LLM-Based Business Intelligence Assistant

A conversational business intelligence application for the [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Users ask business questions in plain English. Google Gemini translates each question into a read-only MongoDB aggregation query, MongoDB calculates the result, and Gemini explains the result in plain language using only the figures returned. Questions about company policies are answered from internal Word and PDF documents stored in the same database, and an interactive dashboard presents the key figures on sales, deliveries and customer reviews.

Capstone project, PROJ-613, Artificial Intelligence and Data Analytics, Saskatchewan Polytechnic (Fall 2026).
Team: Mansi Patel, Amankumar Desai and Aayushi Patel. Professor: Abu Hena Al Muktadir, Ph.D.

## Key results

| Measure | Result |
|---|---|
| Correct answers on 14 reference questions | 62 of 68 logged answers (91.2%) |
| Adapted RoBERTa sentiment model, macro F1 | 60.9% to 69.5% |
| Negative reviews recognized by Llama 3.2 3B, fine-tuned and run with Ollama | 88.5% (adapted RoBERTa: 81.7%) |
| Reviews flagged as possibly fake | 4,382 (4.4%) |

## Main components

| Component | Description |
|---|---|
| Dashboard | Filters by period, customer state and product category; key figures and charts on sales, deliveries and reviews |
| BI Assistant | Chat interface in which Gemini plans MongoDB queries; every query is checked to be read-only before it runs, and each answer shows the query behind it |
| Document search | Full-text search over the return, shipping and seller policies and two business reports |
| Sentiment analysis | Reviews translated from Portuguese with MarianMT and labelled with a RoBERTa classifier adapted to the Olist reviews |
| Review reliability | Four rules that flag potentially fake or unreliable reviews |
| Local language model | Llama 3.2 3B fine-tuned with LoRA (Unsloth, Google Colab) and served locally with Ollama |

## Repository structure

| Folder | Content |
|---|---|
| `scripts/` | Data pipeline, BI Assistant, dashboard and database utilities |
| `notebooks/` | Data inspection, translation, exploratory analysis, sentiment analysis and model adaptation |
| `ollama_sentiment/` | Ollama experiment: training and test data, Modelfiles and notebooks |
| `data/` | Reference answers and data caches |
| `data/documents/` | Company policies and business reports (Word and PDF) |
| `data/raw/` | Olist CSV files (not included, see below) |

## Requirements

- Python 3.10 or later
- [MongoDB Community Server](https://www.mongodb.com/try/download/community) running on `localhost:27017`
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
- Optional: [Ollama](https://ollama.com) for the local language model experiment

## Dataset

The Olist dataset is not included in this repository because of its size.

1. Download it from Kaggle: <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce> (a free Kaggle account is required).
2. Unzip it and place the nine CSV files in `data/raw/`:

```
data/raw/olist_customers_dataset.csv
data/raw/olist_geolocation_dataset.csv
data/raw/olist_order_items_dataset.csv
data/raw/olist_order_payments_dataset.csv
data/raw/olist_order_reviews_dataset.csv
data/raw/olist_orders_dataset.csv
data/raw/olist_products_dataset.csv
data/raw/olist_sellers_dataset.csv
data/raw/product_category_name_translation.csv
```

The dataset contains 99,441 orders placed between September 2016 and October 2018, with customers, sellers, products, payments, deliveries and 99,224 customer reviews.

## Installation

```
git clone <repository-url>
cd BI_Assistant
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source venv/bin/activate`.

Copy `.env.example` to `.env` and enter your own Gemini key:

```
GEMINI_API_KEY=your_key
```

## Building the database

The database `bi_assistant` is built in the following order. All commands are run from the project folder with MongoDB running.

| Step | Command or notebook | Result |
|---|---|---|
| 1 | `python scripts/load_to_mongo.py` | Loads the raw CSV files into MongoDB |
| 2 | `python scripts/prepare_for_chatbot.py` | Builds `orders_enriched` and `sales_items`, applies the business rules and creates indexes |
| 3 | `notebooks/02_review_translation.ipynb` (GPU), then `python scripts/translate_reviews.py` and `python scripts/fix_translations.py` | Translates the reviews into English |
| 4 | `python scripts/sentiment_analysis.py` | Labels the reviews with the original RoBERTa model |
| 5 | `python scripts/load_documents.py` | Loads the policy and report documents with a text-search index |
| 6 | `notebooks/03_exploratory_data_analysis.ipynb` and `notebooks/04_sentiment_and_review_reliability.ipynb` | Exploratory analysis, reliability flags and reference answers |
| 7 | `python scripts/export_reviews_for_training.py`, then `notebooks/05_sentiment_model_adaptation.ipynb` (GPU) | Adapts the sentiment model to the Olist reviews |
| 8 | `notebooks/06_sentiment_model_application.ipynb` | Stores the labels of the adapted model in the database |

Step 1 replaces all collections and is only needed when the database is built from the beginning. The GPU notebooks were run in Google Colab. The adapted sentiment model is not included in the repository because of its size; step 7 recreates it.

## Running the application

```
streamlit run scripts/chat_app.py
```

The application opens on the dashboard. The BI Assistant is available from the navigation bar. Example questions:

- What was the revenue in 2017? (follow-up: Give it month by month)
- What is the average review score for late deliveries?
- What is the refund period for boleto payments?

## Ollama experiment

The folder `ollama_sentiment/` contains a separate experiment in which Llama 3.2 3B was fine-tuned on 3,000 balanced reviews and compared on 600 held-out reviews. Its own README describes the steps in detail:

1. Fine-tune the model in Google Colab with `01_llm_finetuning_with_unsloth.ipynb` and export it as a GGUF file.
2. Create the Ollama model: `ollama create sentiment-finetuned -f Modelfile_finetuned`
3. Compare the models with `02_ollama_model_comparison.ipynb`.

## Database utilities

| Script | Purpose |
|---|---|
| `export_database.py` | Saves a copy of the database to `database_copy/` |
| `import_database.py` | Restores the database from `database_copy/` |

## Limitations

- The dataset contains no returns; cancelled and unavailable orders are used as the closest approximation.
- Sentiment labels for training and evaluation are derived from star ratings, which do not always match the review text.
- The reviews were machine-translated, so translation errors affect the sentiment analysis.
- Answers depend on the availability of the Gemini API.
