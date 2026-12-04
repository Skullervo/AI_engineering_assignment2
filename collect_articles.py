# collect_articles.py: pick one random paper per category and extract its text to texts/
import os, re
import pandas as pd
from pypdf import PdfReader

# 1. Select papers
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())                        # compare titles without punctuation
docs = pd.read_csv("documents.csv", skiprows=1).drop_duplicates(subset="Title")
selected = docs.groupby("Category").sample(n=1, random_state=2026)          # fixed seed -> same papers every run

# 2. Find the PDFs
files = os.listdir("papers")                                                # unzipped PDFs (unzip papers.zip)
os.makedirs("texts", exist_ok=True)

# 3. Extract text
for _, d in selected.iterrows():
    # match by title: list numbering differs from file names, file names may be shortened
    name = next(f for f in files if norm(d.Title).startswith(norm(f.split(" - ", 1)[1][:-4])))
    pages = PdfReader("papers/" + name).pages
    text = "".join(f"\n=== Sivu {i} ===\n{p.extract_text() or ''}" for i, p in enumerate(pages, 1))  # page markers
    open(f"texts/{name[:3]}.txt", "w", encoding="utf-8").write(name + "\n" + text)   # first line = file name
    print(d.Category, "->", name)
print(len(selected), "papers")