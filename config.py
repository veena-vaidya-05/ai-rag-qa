import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vector_store")
INDEX_FILE = os.path.join(VECTOR_STORE_DIR, "faiss.index")
META_FILE = os.path.join(VECTOR_STORE_DIR, "chunks_meta.pkl")

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}

# Embedding model (runs locally, no API key needed)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Chunking
CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150     # overlap between consecutive chunks

# Retrieval
TOP_K = 4               # number of chunks retrieved per query

# Conversational memory
MAX_HISTORY_TURNS = 3    # how many previous Q&A pairs to include as context
SECRET_KEY = "dev-secret-key-change-in-production"  # needed for Flask session (per-browser chat history)

# Ollama (local LLM) settings
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"   # change to whichever model you've pulled via `ollama pull <model>`

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
