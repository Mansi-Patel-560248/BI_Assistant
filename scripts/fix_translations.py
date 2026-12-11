import csv
import random
import re
import unicodedata
from pathlib import Path

import torch
from pymongo import MongoClient, UpdateOne
from transformers import MarianMTModel, MarianTokenizer

TEST_MODE = False

project = Path(__file__).parent.parent
cache_file = project / "data" / "translations_cache.csv"

REPEATED_WORD = re.compile(r"\b(\w+)\b(?:\W+\1\b){3,}", re.IGNORECASE)
STRETCHED = re.compile(r"([^\W\d_])\1{2,}")
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️‍]+")

def has_letters(text):
    return any(ch.isalpha() for ch in text)

def plain(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z ]", "", text).strip()

def one_letter_repeated(text):
    letters = plain(text).replace(" ", "")
    return len(letters) >= 3 and len(set(letters)) == 1

def is_shouting(text):
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 6 and sum(c.isupper() for c in letters) / len(letters) > 0.8

def is_glitch(pt, en):
    if not has_letters(pt):
        return en != pt
    if not has_letters(en):
        return True
    too_long = len(en) > 3 * len(pt) + 30
    return (bool(REPEATED_WORD.search(en)) and not REPEATED_WORD.search(pt)) or too_long

def tidy(pt):
    emojis = "".join(EMOJI.findall(pt))
    text = EMOJI.sub(" ", pt)
    text = STRETCHED.sub(r"\1", text)
    if is_shouting(text):
        text = text.lower()
        text = re.sub(r"(^|[.!?]\s*)(\w)", lambda m: m.group(1) + m.group(2).upper(), text)
    return re.sub(r"\s+", " ", text).strip(), emojis

WORD_LIST = {
    "nao": "No", "n": "No", "sim": "Yes", "ok": "OK", "otimo": "Great", "otima": "Great",
    "otimo produto": "Great product", "bom": "Good", "boa": "Good", "muito bom": "Very good",
    "ruim": "Bad", "pessimo": "Terrible", "pessima": "Terrible", "excelente": "Excellent",
    "perfeito": "Perfect", "perfeita": "Perfect", "lindo": "Beautiful", "linda": "Beautiful",
    "recomendo": "I recommend it", "adorei": "I loved it", "amei": "I loved it", "gostei": "I liked it",
    "nao gostei": "I didn't like it", "nao recebi": "I didn't receive it", "recebi": "I received it",
    "satisfeito": "Satisfied", "satisfeita": "Satisfied", "top": "Top", "show": "Great",
    "maravilhoso": "Wonderful", "maravilhosa": "Wonderful", "regular": "Average", "razoavel": "Reasonable",
    "horrivel": "Horrible", "bla": "Blah", "boom": "Boom", "nada": "Nothing", "obrigado": "Thank you",
    "obrigada": "Thank you", "parabens": "Congratulations", "atrasou": "It was late", "atrasado": "Late",
    "apaixonada": "In love with it", "apaixonado": "In love with it", "muito bom mesmo": "Really very good",
}

def word_list_answer(text, emojis=""):
    english = WORD_LIST[plain(text)] + ("!" if text.rstrip().endswith("!") else "")
    return (english + " " + emojis).strip()

with open(cache_file, encoding="utf-8", newline="") as f:
    cache = {row[0]: row[1] for row in csv.reader(f) if len(row) == 2}

glitched = {pt for pt, en in cache.items() if is_glitch(pt, en)}
messy = {pt for pt in cache if has_letters(pt) and (is_shouting(pt) or STRETCHED.search(pt) or EMOJI.search(pt))}

keep = sorted(pt for pt in glitched if not has_letters(pt) or one_letter_repeated(pt))
redo = sorted((glitched | messy) - set(keep))

fixed = {pt: pt for pt in keep}
to_translate = {}
from_list = []
for pt in redo:
    text, emojis = tidy(pt)
    if plain(text) in WORD_LIST:
        fixed[pt] = word_list_answer(text, emojis)
        from_list.append(pt)
    else:
        to_translate[pt] = (text, emojis)

print(f"{len(cache):,} translations checked")
print(f"  - {len(glitched):,} glitched translations, {len(messy):,} messy texts (ALL CAPS, stretched words or emojis)")
print(f"  - {len(keep):,} only emojis/symbols/keyboard mashing -> keep the original as it is")
print(f"  - {len(from_list):,} common short words                 -> use the built-in word list")
print(f"  - {len(to_translate):,} other texts                        -> tidy and translate again")

glitched_redo = [pt for pt in to_translate if pt in glitched]
if TEST_MODE:
    random.seed(1)
    messy_only = [pt for pt in to_translate if pt not in glitched]
    sample = glitched_redo + random.sample(messy_only, min(25, len(messy_only)))
else:
    sample = list(to_translate)

if sample:
    model_name = "Helsinki-NLP/opus-mt-ROMANCE-en"
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name).eval()
    for i in range(0, len(sample), 16):
        batch = sample[i:i + 16]
        inputs = tokenizer([to_translate[pt][0] for pt in batch], return_tensors="pt",
                           padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            outputs = model.generate(**inputs, num_beams=4, no_repeat_ngram_size=3,
                                     repetition_penalty=1.3, max_new_tokens=256)
        for pt, en in zip(batch, tokenizer.batch_decode(outputs, skip_special_tokens=True)):
            fixed[pt] = (en + " " + to_translate[pt][1]).strip()
        if (i // 16) % 10 == 0 or i + 16 >= len(sample):
            print(f"  translated {min(i + 16, len(sample)):,} / {len(sample):,}")

if TEST_MODE:
    show = lambda pt: f"  {pt[:55]:<55} -> {fixed[pt][:75]}"
    print("\nTEST MODE - nothing has been saved yet.")
    print("\n[Kept as-is]", " ".join(keep)[:400])
    print("\n[Word list]")
    print("\n".join(show(pt) for pt in from_list[:30]))
    print("\n[Glitched - tidied and translated again]")
    print("\n".join(show(pt) for pt in glitched_redo))
    print("\n[Messy text - 25 random examples, tidied and translated again]")
    for pt in sample[len(glitched_redo):]:
        print(f"  PT:     {pt[:100]}\n  BEFORE: {cache[pt][:100]}\n  AFTER:  {fixed[pt][:100]}\n")
    print("Looks better? Set TEST_MODE = False at the top and run again.")
    raise SystemExit

cache.update(fixed)
with open(cache_file, "w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerows(cache.items())

def clean(text):
    return re.sub(r"\s+", " ", text).strip() if isinstance(text, str) else None

reviews = MongoClient("mongodb://localhost:27017/")["bi_assistant"]["order_reviews"]
updates = []
for d in reviews.find({}, {"review_comment_title": 1, "review_comment_message": 1}):
    changes = {}
    for field in ("review_comment_title", "review_comment_message"):
        text = clean(d.get(field))
        if text in fixed:
            changes[field + "_en"] = fixed[text]
    if changes:
        updates.append(UpdateOne({"_id": d["_id"]}, {"$set": changes}))
if updates:
    reviews.bulk_write(updates)

still_bad = sum(is_glitch(pt, en) for pt, en in fixed.items())
print(f"\nDone! Fixed {len(fixed):,} texts: {len(keep):,} kept as-is, {len(from_list):,} from the word list, "
      f"{len(to_translate):,} tidied and translated again.")
print(f"Updated {len(updates):,} reviews in MongoDB. Still glitched after the fix: {still_bad:,}")
print("Next: run  python scripts/sentiment_analysis.py  again (with TEST_MODE = False).")
