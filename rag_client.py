# rag_client.py: shared client for the RAG endpoint (cache, retry, raw log)
import os, json, time
import requests
from dotenv import load_dotenv

# 1. Settings
load_dotenv()                                   # API URL and key from .env
URL = os.environ["RAG_BASE_URL"]
HEADERS = {"Authorization": "Bearer " + os.environ["RAG_API_KEY"]}

RAW_FILE = "raw/responses.jsonl"                # every response is logged here
os.makedirs("raw", exist_ok=True)

# 2. Cache: reuse earlier successful responses to save the request budget
cache = {}
if os.path.exists(RAW_FILE):
    for line in open(RAW_FILE, encoding="utf-8"):
        rec = json.loads(line)
        if rec["status"] == 200:
            cache[rec["route"] + rec["query"]] = rec


# 3. Send one request (cache, retry, log)
def send(route, query, body):
    if route + query in cache:                  # already asked -> no new request
        return cache[route + query]

    for attempt in range(3):                    # retry up to 3 times on 429/502
        start = time.time()
        r = requests.post(URL + route, headers=HEADERS, json=body, timeout=120)
        latency = time.time() - start
        if r.status_code not in (429, 502):
            break
        time.sleep(5)

    try:
        data = r.json()
    except ValueError:                          # non-JSON error body
        data = r.text

    rec = {"route": route, "query": query, "status": r.status_code,
           "latency_s": round(latency, 2), "response": data}
    with open(RAW_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if r.status_code == 200:
        cache[route + query] = rec
    return rec


# 4. The two endpoint routes
def get_context(query):                         # retrieval only
    return send("/v1/context", query, {"query": query})


def chat(query):                                # retrieval + generated answer
    return send("/v1/chat/completions", query,
                {"messages": [{"role": "user", "content": query}]})