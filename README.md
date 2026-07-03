# RAG Document Q&A System

Upload a PDF/DOCX/TXT document and ask natural language questions about it. Answers are generated locally via Ollama, grounded only in the retrieved chunks of your document — with source + page citations.

## Architecture

```
Upload → Extract text → Chunk (800 chars, 150 overlap) → Embed (MiniLM, local)
       → Store in FAISS → Query embeds question → Retrieve top-k chunks
       → Ollama generates answer from chunks + question
```

## Setup

### 1. Install Ollama (local LLM, no API key needed)
```bash
curl -fsSL https://ollama.com/install.sh | sh   # Linux
# or download from https://ollama.com for Windows/Mac

ollama pull llama3.2      # or llama3.2:1b for a smaller/faster model
ollama serve              # starts the local server on port 11434
```

### 2. Install Python dependencies
```bash
cd rag_qa_app
pip install -r requirements.txt
```

### 3. Run the app
```bash
python app.py
```
Visit `http://localhost:5000`

## Project Structure
```
rag_qa_app/
├── app.py                    # Flask routes: /, /upload, /ask, /reset
├── config.py                 # all settings (chunk size, model names, paths)
├── requirements.txt
├── templates/
│   └── index.html            # upload + chat UI
├── utils/
│   ├── __init__.py           # required empty file for package imports
│   ├── document_loader.py    # PDF/DOCX/TXT text extraction
│   ├── chunking.py           # overlapping text chunking
│   ├── embedder.py           # sentence-transformers singleton
│   ├── vector_store.py       # FAISS index build/save/load/search
│   └── llm.py                # Ollama prompt + call
├── uploads/                  # saved uploaded files
└── vector_store/             # persisted FAISS index + metadata (auto-created)
```

**Run all commands from the project root** — imports assume this.

## Usage
1. Upload a document — it's chunked, embedded, and added to the FAISS index (persists across restarts).
2. Ask a question — top-4 most relevant chunks are retrieved and passed to the local LLM with the question.
3. Answer is grounded strictly in retrieved chunks; sources with page numbers and relevance scores are shown below the answer.
4. Upload more documents to add them to the same index (multi-document Q&A). Use Reset to clear.

## Config tuning (`config.py`)
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — larger chunks = more context per chunk, fewer total chunks
- `TOP_K` — how many chunks get passed to the LLM per question
- `OLLAMA_MODEL` — swap for any model you've pulled (`llama3.2`, `mistral`, `phi3`, etc.)
- `EMBEDDING_MODEL` — swap for a larger sentence-transformers model for better accuracy at the cost of speed

## Notes for viva / report
- Cosine similarity is used for retrieval (vectors L2-normalized, FAISS `IndexFlatIP` computes inner product = cosine similarity on normalized vectors).
- Embeddings run 100% locally (`all-MiniLM-L6-v2`, ~80MB, CPU-friendly) — only the generation step calls Ollama, also local. No API keys, no data leaves the machine.
- FAISS index and metadata are persisted to disk (`vector_store/`), so re-running the app doesn't require re-indexing.
