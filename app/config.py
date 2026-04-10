import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ========================
# OLLAMA
# ========================
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "sorc/qwen3.5-claude-4.6-opus:4b")
OLLAMA_CLASSIFICATION_MODEL = os.getenv("OLLAMA_CLASSIFICATION_MODEL", "sorc/qwen3.5-claude-4.6-opus:4b")

# ========================
# EMBEDDING
# ========================
DENSE_MODEL_NAME = os.getenv("DENSE_MODEL_NAME", "AITeamVN/Vietnamese_Embedding")
SPARSE_MODEL_NAME = os.getenv("SPARSE_MODEL_NAME", "prithivida/Splade_PP_en_v1")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "1024"))
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "models_cache")

# ========================
# RERANKER
# ========================
NAME_RERANKER_MODEL = os.getenv("NAME_RERANKER_MODEL", "AITeamVN/Vietnamese_Reranker")

# ========================
# OCR
# ========================
OCR_MODEL_NAME = os.getenv("OCR_MODEL_NAME", "lightonai/LightOnOCR-2-1B")

# ========================
# QDRANT
# ========================
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "knowledgeDB")
QDRANT_SHARD_NUMBER = int(os.getenv("QDRANT_SHARD_NUMBER", "2"))
DENSE_VECTOR_NAME = os.getenv("DENSE_VECTOR_NAME", "dense-vector")
SPARSE_VECTOR_NAME = os.getenv("SPARSE_VECTOR_NAME", "sparse-vector")

# ========================
# REDIS
# ========================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD") or None
REDIS_MAX_MESSAGES = int(os.getenv("REDIS_MAX_MESSAGES", "30"))

# ========================
# FALKORDB
# ========================
FALKORDB_HOST = os.getenv("FALKORDB_HOST", "localhost")
FALKORDB_PORT = int(os.getenv("FALKORDB_PORT", "6379"))
FALKORDB_PASSWORD = os.getenv("FALKORDB_PASSWORD") or None
FALKORDB_GRAPH = os.getenv("FALKORDB_GRAPH", "memories")

# ========================
# LONG-TERM MEMORY
# ========================
RECALL_LIMIT=int(os.getenv("RECALL_LIMIT", "5"))                   
MEMORY_IMPORTANCE=float(os.getenv("MEMORY_IMPORTANCE", "0.6"))          