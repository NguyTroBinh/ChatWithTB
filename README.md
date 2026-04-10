# ChatWithTB — RAG Agent với Bộ Nhớ Dài Hạn

Hệ thống hỏi đáp thông minh kết hợp RAG (Retrieval-Augmented Generation) với bộ nhớ ngắn hạn và dài hạn, chạy hoàn toàn local thông qua Ollama.

---

## Kiến trúc tổng quan

```
┌─────────────────────────────────────────────────────────────────┐
│                          RAGAgent                               │
│                                                                 │
│  User Query                                                     │
│      │                                                          │
│      ├──────────────────┬──────────────────┐                    │
│      ▼                  ▼                  ▼                   │
│  RAG Retrieval     Short-term          Long-term               │
│  (Qdrant)          Memory (Redis)      Memory (FalkorDB + Qdrant)│
│      │                  │                  │                   │
│  Reranker               │                  │                   │
│  (top 5)                │                  │                   │
│      └──────────────────┴──────────────────┘                   │
│                         │                                       │
│                   Build Prompt                                  │
│                         │                                       │
│                   Ollama LLM                                    │
│                         │                                       │
│                      Answer                                     │
│                         │                                       │
│              Save Q&A to Memory                                 │
│         (Redis short + FalkorDB/Qdrant long)                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Các thành phần chính

### 1. LLM — Ollama
- Model chạy hoàn toàn local thông qua [Ollama](https://ollama.com)
- Tích hợp qua `langchain-ollama` (`ChatOllama`)
- Cấu hình: `OLLAMA_BASE_URL`, `OLLAMA_CHAT_MODEL`

### 2. RAG Pipeline

**Ingestion (upload tài liệu):**
```
PDF File
  → OCR (LightOnOCR)         # Trích xuất text từ ảnh/PDF
  → Chunking                 # Chia nhỏ theo Markdown + Semantic
  → Embedding                # Dense (1024d) + Sparse (SPLADE)
  → Qdrant (knowledgeDB)     # Lưu vector
```

**Retrieval (truy vấn):**
```
User Query
  → Hybrid Search (Dense + Sparse, RRF Fusion)
  → CrossEncoder Reranker (AITeamVN/Vietnamese_Reranker)
  → Top 5 chunks
```

**Chunking Strategy** (`app/rag/chunking.py`):
1. Pre-process bảng Markdown
2. Split theo Markdown headers (H1, H2)
3. Structure split nếu chunk > 1200 tokens
4. Smart merge nếu chunk < 200 tokens
5. Semantic split nếu chunk > 700 tokens
6. Hard cap fallback ở 1500 tokens

### 3. Short-term Memory — Redis
- Lưu lịch sử hội thoại theo `tenant_id:user_id`
- Giới hạn `REDIS_MAX_MESSAGES` tin nhắn gần nhất (mặc định 30)
- Tự động trim khi vượt giới hạn
- Cấu hình: `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB`

### 4. Long-term Memory — FalkorDB + Qdrant

**Lưu trữ:**
- **FalkorDB** (graph): lưu Memory nodes với metadata, relationships giữa các ký ức
- **Qdrant** (vector, collection `memories`): lưu embedding để semantic search

**Recall:**
```
Query
  ├── Vector search (Qdrant)     # Semantic similarity
  └── Keyword search (FalkorDB)  # Graph keyword matching
       └── Deduplicate & Sort by score
```

**Enrichment pipeline** (async background):
- Phân loại memory type (Decision, Pattern, Preference, Style, Habit, Insight, Context)
- Trích xuất entities (người, địa điểm, tổ chức)
- Tạo semantic relationships (`SIMILAR_TO`, `PRECEDED_BY`, `EXEMPLIFIES`, ...)
- Auto-summarize nếu content quá dài

**Consolidation scheduler** (background thread):
| Task | Chu kỳ | Mô tả |
|---|---|---|
| Decay | 1 ngày | Giảm importance của ký ức cũ ít truy cập |
| Creative | 7 ngày | Tìm kết nối mới giữa các ký ức |
| Cluster | 30 ngày | Gom nhóm ký ức liên quan |
| Forget | Tắt mặc định | Xóa ký ức importance thấp |

### 5. Embedding Models
| Model | Loại | Dùng cho |
|---|---|---|
| `AITeamVN/Vietnamese_Embedding` | Dense (1024d) | RAG + Long-term memory |
| `prithivida/Splade_PP_en_v1` | Sparse | RAG hybrid search |
| `AITeamVN/Vietnamese_Reranker` | CrossEncoder | Rerank RAG results |

---

## Flow hỏi đáp chi tiết

```
1. User gửi câu hỏi
        │
2. Song song truy vấn 3 nguồn:
   ├── Qdrant (knowledgeDB): hybrid search 20 kết quả
   │       └── Reranker: chọn top 5 chunks liên quan nhất
   ├── Redis: lấy 10 tin nhắn hội thoại gần nhất
   └── FalkorDB + Qdrant (memories): recall ký ức liên quan
        │
3. Build prompt với 3 context:
   ├── [1] Tài liệu tham khảo (RAG)
   ├── [2] Lịch sử hội thoại (short-term)
   └── [3] Bộ nhớ dài hạn (long-term)
        │
4. Gọi Ollama LLM → sinh câu trả lời
        │
5. Lưu Q&A vào memory:
   ├── Redis: push 2 messages (user + assistant)
   └── FalkorDB + Qdrant:
           ├── MERGE Memory node vào graph
           ├── Enqueue embedding (async)
           └── Enqueue enrichment (async)
```

---

## Flow upload tài liệu

```
POST /upload (hoặc gọi IngestionService trực tiếp)
        │
1. OCR: PDF → Markdown text (LightOnOCR-2-1B)
        │
2. Chunking: Markdown → List[Dict] chunks
   (Hybrid: Markdown + Structure + Semantic + Hard cap)
        │
3. Embedding: chunks → Dense vectors + Sparse vectors
        │
4. Upsert vào Qdrant (collection: knowledgeDB)
   - Named vectors: dense-vector (1024d) + sparse-vector
   - Payload indexes: user_id, file_name
        │
5. optimize_indexing(): bật lại HNSW sau upload
```

---

## Cơ sở dữ liệu

| DB | Port | Dùng cho | Dashboard |
|---|---|---|---|
| Redis | 6379 | Short-term memory (chat history) | RedisInsight :5540 |
| FalkorDB | 6380 | Long-term memory (knowledge graph) | FalkorDB Browser :3000 |
| Qdrant | 6333 | RAG vectors + Long-term memory vectors | Qdrant UI :6333/dashboard |

---

## Cài đặt

### Yêu cầu
- Python 3.12+
- [Ollama](https://ollama.com) đã cài và chạy
- Docker (cho Redis, FalkorDB, Qdrant)

### Khởi động services
```bash
docker-compose up -d
```

### Cài dependencies
```bash
pip install -r requirements.txt
```

### Cấu hình
Sao chép và chỉnh sửa file `.env`:
```bash
# Các biến quan trọng cần cấu hình
OLLAMA_CHAT_MODEL=sorc/qwen3.5-claude-4.6-opus:4b          
DENSE_MODEL_NAME=AITeamVN/Vietnamese_Embedding
SPARSE_MODEL_NAME=prithivida/Splade_PP_en_v1
QDRANT_URL=http://localhost:6333
REDIS_HOST=localhost
FALKORDB_HOST=localhost
```

### Chạy
```bash
python main.py
```

---

## Cấu trúc thư mục

```
ChatWithTB/
├── app/
│   ├── agent/
│   │   └── rag_agent.py          # Agent chính, orchestrate toàn bộ flow
│   ├── llm/
│   │   └── ollama_chat.py        # Khởi tạo ChatOllama
│   ├── rag/
│   │   ├── ocr.py                # OCR PDF → Markdown
│   │   ├── chunking.py           # Hybrid chunking strategy
│   │   ├── embedder.py           # Dense + Sparse embedding
│   │   ├── qdrant_store.py       # Vector store (RAG)
│   │   ├── reranker.py           # CrossEncoder reranker
│   │   └── ingestion.py          # Upload pipeline
│   ├── shorttermmemory/
│   │   └── redis_memory.py       # Chat history (Redis)
│   ├── longtermmemory/
│   │   ├── memory_core.py        # Entry point long-term memory
│   │   ├── api/                  # Memory CRUD + Recall endpoints
│   │   ├── classification/       # Phân loại memory type
│   │   ├── consolidation/        # Background decay/cluster/forget
│   │   ├── embedding/            # Async embedding pipeline
│   │   ├── enrichment/           # Async entity + relationship enrichment
│   │   ├── search/               # Vector + keyword search helpers
│   │   ├── stores/               # Qdrant + FalkorDB client init
│   │   └── utils/                # Helpers: scoring, tags, time, ...
│   └── config.py                 # Tập trung config từ .env
├── data/                         # Thư mục chứa tài liệu cần upload
├── docker-compose.yml
├── requirements.txt
├── main.py                       # Entry point CLI
└── .env
```
