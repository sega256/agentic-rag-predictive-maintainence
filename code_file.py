
# Imports
# ==============================
from typing import TypedDict, List, Optional
import json

from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

import os
os.environ["GROQ_API_KEY"] ="PUT YOUR API KEY HERE"


# Setup Models
# ==============================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')


# Sample Docs
# ==============================

documents = [
    {
        "text": "Step 1: Check power supply. Step 2: Restart router.",
        "metadata": {"machine": "router", "model": "XR500", "version": "v2"},
    },
    {
        "text": "Step 1: Inspect cooling fan. Step 2: Replace if faulty.",
        "metadata": {"machine": "router", "model": "XR500", "version": "v2"},
    },
    {
        "text": "Step 1: Check signal strength. Step 2: Reset modem.",
        "metadata": {"machine": "modem", "model": "M200", "version": "v1"},
    },
]

texts = [d["text"] for d in documents]
metadatas = [d["metadata"] for d in documents]

vectorstore = FAISS.from_texts(texts, embedding_model, metadatas=metadatas)

# tokenized_corpus = [t.split() for t in texts]
# bm25 = BM25Okapi(tokenized_corpus)


# STATE
# ==============================
class AgentState(TypedDict):
    query: str
    machine: Optional[str]
    filtered_docs: Optional[List[dict]]
    retrieved_docs: Optional[List[str]]
    steps: Optional[str]
    answer: Optional[dict]
    followup_needed: Optional[bool]

# ==============================
# NODES
# ==============================
def check_ambiguity(state):
    result = llm.invoke(f"Is this ambiguous? {state['query']} Answer YES or NO.").content
    return {"followup_needed": "YES" in result.upper()}

def identify_machine(state):
    q = state["query"].lower()
    if "router" in q:
        return {"machine": "router"}
    elif "modem" in q:
        return {"machine": "modem"}
    else:
        return {"machine": "unknown"}

def metadata_filter(state):
    machine = state["machine"]
    filtered = [d for d in documents if d["metadata"]["machine"] == machine]
    if not filtered:
        filtered = documents  # fallback
    return {"filtered_docs": filtered}

def retrieve_docs(state):
    query = state["query"]
    docs = state.get("filtered_docs", [])

    if not docs:
        return {"retrieved_docs": []}

    corpus = [d["text"] for d in docs]

    if len(corpus) == 0:
        return {"retrieved_docs": []}

    # BM25
    tokenized = [c.split() for c in corpus]
    bm25_local = BM25Okapi(tokenized)
    scores = bm25_local.get_scores(query.split())

    bm25_docs = [
        corpus[i]
        for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:2]
    ]

    # Vector search
    try:
        vector_docs = vectorstore.similarity_search(
            query,
            k=2,
            filter={"machine": state["machine"]}
        )
        vector_docs = [doc.page_content for doc in vector_docs]
    except:
        vector_docs = []

    combined = list(set(bm25_docs + vector_docs))

    return {"retrieved_docs": combined}

def rerank_docs(state):
    docs = state["retrieved_docs"]
    if not docs:
        return {"retrieved_docs": []}

    pairs = [(state["query"], d) for d in docs]
    scores = cross_encoder.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return {"retrieved_docs": [doc for doc, _ in ranked[:2]]}

def extract_steps(state):
    docs = state.get("retrieved_docs", [])

    if not docs:
        return {"steps": []}

    context = "\n".join(docs)

    prompt = f"""
    Extract troubleshooting steps from the text.

    RULES:
    - Convert into clean bullet steps
    - Do NOT return NONE
    - Always return at least 1 step if any instruction exists

    Text:
    {context}

    Output format:
    ["step1", "step2"]
    """

    try:
        steps = llm.invoke(prompt).content
        steps = json.loads(steps)
    except:
        # 🔥 fallback (CRITICAL)
        steps = [context]

    return {"steps": steps}

def generate_answer(state):
    steps = state["steps"]

    if not steps:
        return {"answer": {
            "steps": [],
            "precautions": [],
            "tools_required": [],
            "status": "insufficient_data"
        }}

    prompt = f"""
    Convert the steps into structured JSON.

    Steps:
    {steps}

    Output:
    {{
        "steps": [...],
        "precautions": ["Ensure safety while handling device"],
        "tools_required": ["Basic toolkit"],
        "status": "resolved"
    }}
    """

    response = llm.invoke(prompt).content

    try:
        parsed = json.loads(response)
    except:
        parsed = {
            "steps": steps,
            "precautions": [],
            "tools_required": [],
            "status": "resolved"
        }

    return {"answer": parsed}

def validate_output(state):
    ans = state["answer"]

    # ❌ Don't kill valid outputs
    if isinstance(ans, dict) and ans.get("steps"):
        return {"answer": ans}

    return {"answer": {
        "steps": [],
        "precautions": [],
        "tools_required": [],
        "status": "insufficient_data"
    }}

# ==============================
# GRAPH
# ==============================
graph = StateGraph(AgentState)

graph.add_node("check_ambiguity", check_ambiguity)
graph.add_node("identify_machine", identify_machine)
graph.add_node("metadata_filter", metadata_filter)
graph.add_node("retrieve_docs", retrieve_docs)
graph.add_node("rerank_docs", rerank_docs)
graph.add_node("extract_steps", extract_steps)
graph.add_node("generate_answer", generate_answer)
graph.add_node("validate_output", validate_output)

graph.set_entry_point("check_ambiguity")

graph.add_conditional_edges(
    "check_ambiguity",
    lambda x: "identify_machine"
)

graph.add_edge("identify_machine", "metadata_filter")
graph.add_edge("metadata_filter", "retrieve_docs")
graph.add_edge("retrieve_docs", "rerank_docs")
graph.add_edge("rerank_docs", "extract_steps")
graph.add_edge("extract_steps", "generate_answer")
graph.add_edge("generate_answer", "validate_output")
graph.add_edge("validate_output", END)

app = graph.compile()


# RAGAS WRAPPER
# ==============================
def get_rag_response(query):
    result = app.invoke({"query": query})

    return {
        "answer": str(result["answer"]),
        "contexts": result.get("retrieved_docs", [])
    }


# RAGAS SETUP FOR GROQ.
# ==============================
ragas_llm = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embedding_model)


# RAGAS DATASET
# ==============================
data = {
    "question": [
        "Router overheating",
        "Modem not connecting"
    ],
    "ground_truth": [
        "Check cooling fan and ventilation",
        "Check signal strength and reset modem"
    ]
}

dataset = Dataset.from_dict(data)

answers = []
contexts = []

for q in dataset["question"]:
    res = get_rag_response(q)
    answers.append(res["answer"])
    contexts.append(res["contexts"])

dataset = dataset.add_column("answer", answers)
dataset = dataset.add_column("contexts", contexts)


# RAGAS EVALUATION (FIXED)
# ==============================
result = evaluate(
    dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ],
    llm=ragas_llm,
    embeddings=ragas_embeddings
)

print("\nRAGAS Evaluation:\n", result)


# TEST RUN
# ==============================
if __name__ == "__main__":
    output = app.invoke({"query": "Router overheating"})

    print("\nFINAL OUTPUT:\n")
    print(json.dumps(output["answer"], indent=2))