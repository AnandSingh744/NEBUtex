"""Central settings. Every value can be overridden with an environment variable."""

import os
from pathlib import Path

from dotenv import load_dotenv

# The project folder (one level above this package). All paths below are anchored to it,
# so they work no matter which folder a command is run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load secrets (like DATABASE_URL) from a local .env file if there is one. Real environment
# variables win over .env, and .env is git-ignored so secrets never reach GitHub.
load_dotenv(PROJECT_ROOT / ".env")

# PostgreSQL connection string (contains a password: keep it in .env or app secrets, never in code).
DATABASE_URL = os.getenv("DATABASE_URL", "")
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
PROCESSED_DIR = DATA_DIR / "processed"  # chunks (.jsonl), vectors (.npy), manifest.json
PAPERS_DIR = DATA_DIR / "papers"        # original PDFs (uploads are saved here too)
EVAL_DIR = PROJECT_ROOT / "eval"

# Which LLM service to use:
#   "ollama"            - local Ollama (default; free and private, runs on this machine)
#   "openai_compatible" - a hosted API that speaks the OpenAI format, e.g. Groq's free tier (used in the cloud)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
if LLM_PROVIDER not in ("ollama", "openai_compatible"):
    raise ValueError(f"LLM_PROVIDER must be 'ollama' or 'openai_compatible', got {LLM_PROVIDER!r}")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
# For openai_compatible only. The key is a secret: set it in the environment, never in code.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# Default model per provider. Hosted models get retired (Groq retired llama-3.1-8b-instant in
# Aug 2026), so override with LLM_MODEL when needed. Locally, "llama3.2:3b" is faster but weaker.
MODEL = os.getenv("LLM_MODEL", "llama3.1:8b" if LLM_PROVIDER == "ollama" else "openai/gpt-oss-20b")

# Reasoning models (like gpt-oss) "think" before answering, and that thinking counts toward
# MAX_OUTPUT_TOKENS. "low" keeps it short. Empty = don't send the setting (for other models).
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low" if "gpt-oss" in MODEL else "")

# 0 = always pick the most likely token (deterministic); higher = more varied.
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Model that GRADES answers during evaluation (eval/answer_eval.py). Defaults to the answering
# model: free and already downloaded, but a model tends to favour answers like its own.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", MODEL)

# Hard cap on generated tokens, so one reply can't run forever.
MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024"))

# Max tokens the model can see in one call (input + output combined).
# Ollama uses a small default unless told otherwise, and silently drops the
# oldest text when it overflows. Bigger = more RAM.
CONTEXT_WINDOW = int(os.getenv("LLM_CONTEXT_WINDOW", "8192"))

# Retries for transient failures (server down/busy, rate limits, timeouts).
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
RETRY_BASE_DELAY = float(os.getenv("LLM_RETRY_BASE_DELAY", "1.0"))  # seconds; doubles each retry

# Give up if the server sends nothing for this many seconds.
REQUEST_TIMEOUT = float(os.getenv("LLM_REQUEST_TIMEOUT", "120"))

# Embedding model (runs locally via fastembed/ONNX; ~67 MB, downloaded once).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))  # numbers per vector for this model
# BGE models were trained with this prefix on search queries (not on passages).
EMBEDDING_QUERY_PREFIX = os.getenv(
    "EMBEDDING_QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)
# Where downloaded models are kept (fastembed's default is a temp folder wiped on reboot).
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", str(PROJECT_ROOT / "models"))

# Chroma vector database folder. It's a derived index: rebuildable from data/processed.
CHROMA_DIR = os.getenv("CHROMA_DIR", str(DATA_DIR / "chroma"))

# RAG: how many chunks to retrieve, and the max total size of sources put in the prompt.
# 12,000 chars is ~3,000 tokens, leaving plenty of room in the context window for the answer.
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
# How passages are found: "vector" (meaning only) or "hybrid" (meaning + keywords, merged by rank).
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")
# How many candidates each search contributes before merging/reranking.
RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
# Re-order the candidates with a cross-encoder before keeping the top k. Empty = no reranking.
# Rewrite/split the question into search queries with one LLM call before searching ("1" = on).
QUERY_PLANNING = os.getenv("QUERY_PLANNING", "0") == "1"
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2")  # 0.12 GB; BAAI/bge-reranker-base is better but 1 GB
RAG_MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000"))

# Access control (secrets: set in .env or app secrets, never in code). Empty = no check.
APP_PASSWORD = os.getenv("APP_PASSWORD", "")  # web page
API_KEY = os.getenv("API_KEY", "")            # REST API, sent as the X-API-Key header
# Questions and workflows allowed per minute, for everyone together (protects the free LLM quota).
QUESTIONS_PER_MINUTE = int(os.getenv("QUESTIONS_PER_MINUTE", "10"))

# Largest PDF the API accepts.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
