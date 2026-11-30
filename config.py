"""Central settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

# Paths
DOCS_DIR = Path(os.getenv("DOCS_DIR", "data/docs"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", "index"))
LOG_DIR = Path(os.getenv("LOG_DIR", "data/logs"))

# Models
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")  # writes the customer-facing answer

NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-MiniLM2-L6-H768")
INTENT_THRESHOLD = float(os.getenv("INTENT_THRESHOLD", "0.65"))

# bge models work best with this instruction prepended to queries (not documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Chunking (recursive splitter, sizes in characters)
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval
CANDIDATES = int(os.getenv("CANDIDATES", "20"))  # fetched from each retriever before fusion
TOP_N = int(os.getenv("TOP_N", "4"))  # passages sent to the LLM after reranking

# Safety gates. Tune both on your eval set.
# Cross-encoder scores are raw logits: below this, don't even call the LLM.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-3.0"))
# Grounding-check confidence required to auto-answer.
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.6"))

MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))

# If set, API requests must send a matching X-API-Key header.
API_KEY = os.getenv("API_KEY", "")
