# run_ragas.py: score the answers with Ragas (Lehmus judge) and print the results
import os, json, inspect
import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import (
    Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall, FactualCorrectness)

# 1. Judge, embeddings and metrics
load_dotenv()
client = AsyncOpenAI(base_url=os.environ["LEHMUS_BASE_URL"], api_key=os.environ["LEHMUS_API_KEY"], timeout=300)
llm = llm_factory(os.environ["JUDGE_LARGE"], client=client, max_tokens=8192)       # judge: GPT OSS 120B
emb = embedding_factory("openai", model=os.environ["EMBED_MODEL"], client=client)  # for AnswerRelevancy

METRICS = {
    "faithfulness": Faithfulness(llm=llm),                              # answer supported by chunks?
    "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),       # answer addresses the question?
    "context_precision": ContextPrecision(llm=llm),                     # relevant chunks ranked first?
    "context_recall": ContextRecall(llm=llm),                           # chunks contain what is needed?
    "factual_correctness": FactualCorrectness(llm=llm),                 # answer matches the reference?
}
OUT = "ragas_scores_large.jsonl"                                        # each score saved immediately

# 2. Scoring
done = set()                                                            # skip already scored pairs
if os.path.exists(OUT):
    done = {(r["id"], r["metric"]) for r in map(json.loads, open(OUT, encoding="utf-8")) if r["value"] is not None}

for row in map(json.loads, open("ragas_input.jsonl", encoding="utf-8")):
    for name, metric in METRICS.items():
        if (row["id"], name) in done:
            continue
        if row["type"] == "out_of_scope" and name in ("context_precision", "context_recall", "factual_correctness"):
            continue                                                    # no reference answer
        args = {k: row[k] for k in inspect.signature(metric.ascore).parameters if k in row}  # fields the metric needs
        try:
            value, error = float(metric.score(**args).value), None
        except Exception as e:                                          # log the error and continue
            value, error = None, str(e)[:200]
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": row["id"], "type": row["type"], "metric": name,
                                "judge": "large", "value": value, "error": error}) + "\n")
        print(f"{row['id']:<20} {name:<20} {value if error is None else 'ERROR: ' + error}")

# 3. Analysis (printed only)
scores = pd.read_json(OUT, lines=True).dropna(subset=["value"])
inp = pd.read_json("ragas_input.jsonl", lines=True)

def doc_hit(row):                                                      # was the expected paper retrieved?
    if row["expected_source"] == "none":
        return None
    expected = [s.split(" (p.")[0] for s in row["expected_source"].split("; ")]
    return all(any(e in s for s in row["sources"]) for e in expected)  # multi-hop: all papers needed

inp["doc_hit"] = inp.apply(doc_hit, axis=1).astype(float)
inp["refusal"] = inp["response"].str.lower().str.match(               # answer starts with a refusal
    r"i don.t know|sorry, i don.t have|the context (?:provided )?does not (?:provide|contain)")

# 4. Results table per question type
table = scores.pivot_table(index="type", columns="metric", values="value", aggfunc="mean")
table.loc["ALL"] = scores.groupby("metric")["value"].mean()
for col in ["doc_hit", "refusal"]:
    table[col] = inp.groupby("type")[col].mean()
    table.loc["ALL", col] = inp[col].mean()
table.insert(0, "n", inp["type"].value_counts())
table.loc["ALL", "n"] = len(inp)
print("\nRESULTS (0-1):")
print(table.round(2).to_string())

fc = scores[scores.metric == "factual_correctness"]["value"]           # reliability check for FC
print(f"\nFactualCorrectness = 0: {(fc == 0).sum()}/{len(fc)} answers")

# ---------- 5. Save scores as a readable CSV (one row per question) ----------
scores = pd.read_json(OUT, lines=True)
wide = scores.pivot_table(index=["id", "type"], columns="metric", values="value").round(3).reset_index()
wide.to_csv("ragas_scores.csv", index=False)
print("Saved ragas_scores.csv")