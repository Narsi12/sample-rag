"""
Central place for the knobs this project is meant to help you compare:
embedding model, chunking strategy, retrieval mode, generation model.
Change a value here to see how it affects the rest of the pipeline instead
of hunting through call sites.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- Ollama (local, no API key) ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# --- Embeddings ---
# nomic-embed-text: 768 dims, runs locally via Ollama.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_DIMENSIONS = 768

# --- Generation ---
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
CHAT_TEMPERATURE = 0.2

# --- Chunking ---
# One of: "fixed", "recursive", "token", "semantic", "parent_child"
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "recursive")
CHUNK_SIZE = 800          # characters (or tokens, for the token strategy)
CHUNK_OVERLAP = 120

# --- Retrieval ---
# One of: "similarity", "mmr", "hybrid"
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "similarity")
TOP_K = 5
MMR_LAMBDA = 0.5           # 1.0 = pure relevance, 0.0 = pure diversity
MMR_FETCH_K = 20           # candidate pool MMR selects TOP_K from

# --- Prompting ---
# Token budget for the packed CONTEXT section (retrieved chunks), not
# counting the system instructions/question. llama3.2:3b's window is huge
# (131072 tokens per `ollama list`), but on CPU-only hardware more context
# means slower generation, so this stays deliberately modest.
MAX_CONTEXT_TOKENS = 3000

# --- Storage ---
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "storage/uploads")
