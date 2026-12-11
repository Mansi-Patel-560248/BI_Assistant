import re
from datetime import datetime
from pathlib import Path

from docx import Document
from pymongo import MongoClient, TEXT
from pypdf import PdfReader

project = Path(__file__).parent.parent
docs_folder = project / "data" / "documents"

HEADING = re.compile(r"^\d{1,2}\.\s+[A-Z]")
MAX_WORDS = 250


def read_docx(path):
    doc = Document(path)
    lines = []
    for block in doc.element.body.iterchildren():
        tag = block.tag.split("}")[-1]
        if tag == "p":
            text = "".join(t.text or "" for t in block.iter() if t.tag.endswith("}t")).strip()
            if text:
                lines.append(text)
        elif tag == "tbl":
            for row in block.iter():
                if row.tag.endswith("}tr"):
                    cells = []
                    for cell in row.iter():
                        if cell.tag.endswith("}tc"):
                            cells.append("".join(t.text or "" for t in cell.iter() if t.tag.endswith("}t")).strip())
                    lines.append(" | ".join(cells))
    title = doc.core_properties.title or (lines[0] if lines else path.stem)
    return title, lines


def read_pdf(path):
    reader = PdfReader(path)
    lines = []
    for page in reader.pages:
        for line in (page.extract_text() or "").splitlines():
            line = line.strip()
            if line and not re.search(r"\|\s*Page \d+$", line):
                lines.append(line)
    title = (reader.metadata.title if reader.metadata else None) or (lines[0] if lines else path.stem)
    return title, lines


def split_into_sections(lines):
    sections, current, body = [], "Introduction", []
    for line in lines:
        if HEADING.match(line) and len(line) < 80:
            if body:
                sections.append((current, body))
            current, body = line, []
        else:
            body.append(line)
    if body:
        sections.append((current, body))
    if len(sections) == 1 and sections[0][0] == "Introduction":
        sections = [("Full text", sections[0][1])]
    return sections


def chunk(text):
    words = text.split()
    return [" ".join(words[i:i + MAX_WORDS]) for i in range(0, len(words), MAX_WORDS)] or [""]


client = MongoClient("mongodb://localhost:27017/")
db = client["bi_assistant"]
db.documents.drop()

files = sorted(p for p in docs_folder.iterdir() if p.suffix.lower() in (".docx", ".pdf"))
if not files:
    raise SystemExit(f"No .docx or .pdf files found in {docs_folder}")

records = []
for path in files:
    title, lines = read_docx(path) if path.suffix.lower() == ".docx" else read_pdf(path)
    sections = split_into_sections(lines)
    n = 0
    for section, body in sections:
        for piece in chunk(" ".join(body)):
            n += 1
            records.append({
                "file_name": path.name,
                "file_type": path.suffix.lower().lstrip("."),
                "title": title,
                "section": section,
                "chunk_number": n,
                "text": piece,
                "word_count": len(piece.split()),
                "loaded_at": datetime.now(),
            })
    print(f"{path.name}: {len(sections)} sections, {n} chunks")

db.documents.insert_many(records)

db.documents.create_index([("section", TEXT), ("text", TEXT), ("title", TEXT)],
                          weights={"section": 3, "title": 2, "text": 1}, name="document_search")
print(f"\nSaved {len(records)} chunks from {len(files)} files into the 'documents' collection.")

question = "how long does a boleto refund take"
results = db.documents.find(
    {"$text": {"$search": question}},
    {"score": {"$meta": "textScore"}, "title": 1, "section": 1, "text": 1},
).sort([("score", {"$meta": "textScore"})]).limit(2)

print(f'\nTest search: "{question}"')
for r in results:
    print(f"  -> {r['title']} / {r['section']}\n     {r['text'][:200]}...")
