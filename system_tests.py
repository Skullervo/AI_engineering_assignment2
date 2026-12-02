# system_tests.py: black-box system tests: coverage, error handling, latency
import os, re, json, time
import requests                                 # direct requests for error tests (bypass the cache)
import pandas as pd
from dotenv import load_dotenv
from rag_client import get_context

load_dotenv()
URL = os.environ["RAG_BASE_URL"]
AUTH = {"Authorization": "Bearer " + os.environ["RAG_API_KEY"], "Content-Type": "application/json"}
OUT = "system_tests.jsonl"                      # raw responses of the error tests

# ---------- 1. Coverage: can every paper be found by its title? ----------
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())           # file names lack some punctuation (e.g. ":")
docs = pd.read_csv("documents.csv", skiprows=1).drop_duplicates(subset="Title")
found, missed = 0, []
for title in docs["Title"]:
    rec = get_context(title)                                    # cached if already asked
    ctxs = rec["response"].get("contexts", []) if rec["status"] == 200 else []
    names = [norm(c["source"].split(" - ", 1)[-1].removesuffix(".pdf")) for c in ctxs]
    if any(n and norm(title).startswith(n) for n in names):     # file names may be shortened
        found += 1
    else:
        missed.append(title)
print(f"COVERAGE: {found}/{found + len(missed)} found by title. Missing:")
print("\n".join("  " + m for m in missed))

# ---------- 2. Error handling: how does the API react to invalid requests? ----------
CASES = [                                                       # (name, method, route, headers, JSON body, raw data)
    ("no_api_key", "POST", "/v1/context", {"Content-Type": "application/json"}, {"query": "What is WOLF?"}, None),
    ("wrong_api_key", "POST", "/v1/context", {**AUTH, "Authorization": "Bearer wrong"}, {"query": "What is WOLF?"}, None),
    ("malformed_json", "POST", "/v1/context", AUTH, None, '{"query": "What is'),
    ("missing_field", "POST", "/v1/context", AUTH, {}, None),
    ("empty_query", "POST", "/v1/context", AUTH, {"query": ""}, None),
    ("empty_messages", "POST", "/v1/chat/completions", AUTH, {"messages": []}, None),
    ("very_long_input", "POST", "/v1/chat/completions", AUTH, {"messages": [{"role": "user", "content": "What is WOLF? " * 3000}]}, None),
    ("wrong_method", "GET", "/v1/context", AUTH, None, None),
    ("unknown_route", "POST", "/v1/unknown", AUTH, {"query": "x"}, None),
]
if not os.path.exists(OUT):                                     # run only once
    for name, method, route, headers, body, data in CASES:
        start = time.time()
        r = requests.request(method, URL + route, headers=headers, json=body, data=data, timeout=120)
        rec = {"test": "error_handling", "case": name, "status": r.status_code,
               "latency_s": round(time.time() - start, 2), "body": r.text}
        open(OUT, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
        time.sleep(1)                                           # pause between requests
print("\nERROR HANDLING:")
for r in map(json.loads, open(OUT, encoding="utf-8")):
    if r["test"] == "error_handling":
        print(f"  {r['case']:<16} HTTP {r['status']} | {r['body'][:80]}")

# ---------- 3. Latency: all logged successful requests ----------
raw = pd.read_json("raw/responses.jsonl", lines=True)
raw = raw[raw.status == 200]
lat = raw.groupby("route").latency_s
print("\nLATENCY (s):")
print(pd.DataFrame({"n": lat.count(), "median": lat.median(), "p95": lat.quantile(0.95), "max": lat.max()}).round(2))