Technicians often struggle to find exact troubleshooting steps across large volumes of manuals and SOPs. This system helps by converting natural language queries into precise, step-by-step solutions.

Architecture:

User Query
   ↓
Query Understanding (Intent + Entity)
   ↓
Metadata Filtering
   ↓
Hybrid Retrieval (BM25 + Vector DB)
   ↓
Re-ranking (Cross Encoder)
   ↓
Step Extraction
   ↓
Structured JSON Output
   ↓
Validation

⚙️ Tech Stack
LangGraph (Agent orchestration)
LangChain
FAISS (Vector DB)
BM25 (Keyword retrieval)
Sentence Transformers (Embeddings + Re-ranking)
Groq LLM (LLaMA 3)
RAGAS (Evaluation)

🚀 Features
✅ Agentic RAG pipeline
✅ Metadata-aware retrieval
✅ Hybrid search (semantic + keyword)
✅ Cross-encoder re-ranking
✅ Structured JSON outputs
✅ Robust error handling
✅ RAGAS-based evaluation
