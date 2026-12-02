# Assignment 2: Evaluating the LiteratureExplorer RAG endpoint

LiteratureExplorer is a RAG system over scientific articles on AI Engineering. This assignment evaluates it
from the outside, through its API, in two ways:

1. Outputs: answers to a test set scored with Ragas, using a Lehmus model as the judge.
2. System: coverage of the document collection, error handling and latency.

## Setup (WSL / Linux)

```bash
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
pip install requests python-dotenv pandas pypdf openai ragas==0.4.4
```

## Environment variables
Copy `.env.example` to `.env` and fill in the values (`.env` is never committed).

## Data
Course data: `documents.csv` (the document list) is included. 
Download `papers.zip` separately (not committed) and run `unzip papers.zip`.

## Endpoint rules and how the code follows them

| Rule | Implementation (`rag_client.py`) |
|---|---|
| At most 2–3 parallel requests | Requests are sent one at a time. |
| Wait and retry on HTTP 429 / 502 | Waits 5 s and retries, at most 3 attempts. |
| Stay below ~1,000 requests | ≈440 successful requests in total. |
| Cache the responses | Every response is logged to `raw/responses.jsonl`; successful ones are reused, so rerunning a script sends no new requests. |
| Keep API keys secret | Keys and URLs are read from `.env`, which is in `.gitignore`. |

`run_ragas.py` also saves every judge score immediately and skips scores that already exist, so an
interrupted run can be resumed and a finished one is never repeated.

## Workflow:

| Step | Task | Command | Output |
|---|---|---|---|
| 0 | Explore what both routes return | `python explore.py` | terminal |
| 1 | Pick one random paper per category (fixed seed) and extract its text | `python collect_articles.py` | `texts/` |
| 2 | Build the test set | – (see below) | `testset.csv` |
| 3 | Ask the test questions from the endpoint | `python collect_responses.py` | `ragas_input.jsonl`, `responses.csv` |
| 4 | Score the outputs with Ragas and print the results table | `python run_ragas.py` | `ragas_scores_large.jsonl`, terminal |
| 5 | System tests: coverage, error handling, latency | `python system_tests.py` | `system_tests.jsonl`, terminal |

Rerunning step 4 or 5 only prints the results again; it does not call the endpoint or the judge.

**Step 2 (test set).** 

- 40 questions from 28 papers: 
    - 14 detail, 14 numeric, 
    - 3 multi-hop, 
    - 3 false premise,
    - 3 out-of-scope, 
    - 2 informal, 
    - 1 Finnish. 
- The questions and references were drafted with Claude from the extracted texts. 
- Each reference has an evidence quote from the paper. 
- The quotes were checked automatically against the texts (which also gives the page in `source`) and spot-checked against the PDFs. 

**Step 4 (Ragas metrics).** 
- Faithfulness and Answer Relevancy (all 40 questions); 
- Context Precision,
- Context Recall and Factual Correctness (37 questions; 
- the out-of-scope questions have no reference answer).

The script also prints the share of questions where the expected paper was retrieved and the share of refusals.

Judge: GPT OSS 120B on Lehmus; 
Embeddings: the Lehmus embedding model.
