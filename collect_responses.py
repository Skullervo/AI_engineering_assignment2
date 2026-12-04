# collect_responses.py: send test set questions to the endpoint and store answers in Ragas format
import json
import pandas as pd
from rag_client import chat

# 1. Load the test set
testset = pd.read_csv("testset.csv")

# 2. Ask each question and save the answer
with open("ragas_input.jsonl", "w", encoding="utf-8") as f:     # rewritten on every run
    for _, row in testset.iterrows():
        rec = chat(row["question"])                             # cached if already asked
        ok = rec["status"] == 200
        resp = rec["response"] if ok else {}

        out = {
            "id": row["id"],
            "type": row["type"],
            "user_input": row["question"],                      # Ragas fields: question,
            "response": resp["choices"][0]["message"]["content"] if ok else "",   # answer,
            "retrieved_contexts": [c["text"] for c in resp.get("contexts", [])],  # chunks,
            "reference": row["reference"],                      # ground truth
            "sources": [c["source"] for c in resp.get("contexts", [])],  # papers of the chunks
            "scores": [c["score"] for c in resp.get("contexts", [])],    # similarity scores
            "expected_source": row["source"],
            "status": rec["status"],
            "latency_s": rec["latency_s"],
        }
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"{row['id']:<20} HTTP {rec['status']} | {rec['latency_s']} s | {out['response'][:70]}")

# 3. Readable summary without the long chunk texts
df = pd.read_json("ragas_input.jsonl", lines=True)
df["sources"] = df["sources"].apply(lambda s: "; ".join(s))
df[["id", "type", "user_input", "reference", "response",
    "expected_source", "sources", "status", "latency_s"]].to_csv("responses.csv", index=False)

print("\nDone -> ragas_input.jsonl (Ragas) and responses.csv (readable).")