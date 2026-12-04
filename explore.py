# explore.py: step 0, inspect what the endpoint returns on both routes
from rag_client import get_context, chat

# 1. Test questions
QUESTIONS = [
    "What is WOLF?",                                    # example from the assignment
    "What is retrieval-augmented generation (RAG)?",    # general topic in the collection
    "Where does Santa Claus live?",                     # out of scope: does it refuse?
    "Mitä on retrieval-augmented generation (RAG)?",    # Finnish: does retrieval work?
]

# 2. Ask both routes and compare
for q in QUESTIONS:
    print("=" * 60)
    print("QUESTION:", q)

    ctx = get_context(q)                # retrieval only
    ans = chat(q)                       # retrieval + answer
    print("Latency /context:", ctx["latency_s"], "s | /chat:", ans["latency_s"], "s")

    ctx_chunks = ctx["response"]["contexts"]
    chat_chunks = ans["response"]["contexts"]
    print("Chunks:", len(ctx_chunks), "| same on both routes:",
          [c["text"] for c in ctx_chunks] == [c["text"] for c in chat_chunks])

    # 3. Show the retrieved chunks and the answer
    for c in ctx_chunks:                # score, length, page and source of each chunk
        print(f"  {c['score']:.2f} | {len(c['text']):5d} chars | p.{c.get('page')} | {c['source']}")

    print("ANSWER:", ans["response"]["choices"][0]["message"]["content"])