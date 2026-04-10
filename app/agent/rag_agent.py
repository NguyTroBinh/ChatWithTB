from __future__ import annotations

import logging
import uuid
from typing import List, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.llm.ollama_chat import get_llm
from app.rag.reranker import RerankerService
from app.rag.qdrant_store import VectorStoreService
from app.shorttermmemory.redis_memory import ShortTermMemoryService

from app.config import RECALL_LIMIT, MEMORY_IMPORTANCE

logger = logging.getLogger(__name__)

# Long-term memory
def _build_core() -> Any:
    from app.longtermmemory.memory_core import MemoryCore
    core = MemoryCore(logger=logging.getLogger("automem"))
    core.initialize()
    return core

# Context builders

def _format_rag_context(search_results: List[Any]) -> str:
    if not search_results:
        return "Không có thông tin ngữ cảnh."
    
    formatted_chunks = []
    for i, point in enumerate(search_results):
        payload = getattr(point, "payload", {}) if not isinstance(point, dict) else point.get("payload", {})
        content = (payload.get('content') or payload.get('text') or "").strip()
        file_name = payload.get("file_name", "Không xác định")
            
        # Thêm header cho từng chunk để LLM phân biệt
        chunk_text = f"--- TÀI LIỆU SỐ [{i+1}] ---\n(Nguồn: {file_name})\nNội dung:\n{content}\n"
        formatted_chunks.append(chunk_text)

    return "\n\n".join(formatted_chunks)


def _format_short_term(chat_history: List[Any]) -> str:
    if not chat_history:
        return "Không có lịch sử trò chuyện gần đây"
        
    history_str = ""
    for msg in chat_history:
        role = "user" if msg['role'] == 'user' else "assistant"
        history_str += f"{role}: {msg['content']}\n"

    return history_str


def _format_long_term(memories: List[dict]) -> str:
    """Chuyển danh sách ký ức thành đoạn text cho system prompt."""
    if not memories:
        return "Không có bộ nhớ liên quan"

    lines = ["=== Bộ nhớ liên quan ==="]
    for i, item in enumerate(memories, 1):
        mem = item.get("memory") or {}
        content = mem.get("content") or item.get("content") or ""
        mem_type = mem.get("type", "")
        ts = (mem.get("timestamp") or "")[:10]  # chỉ lấy ngày
        score = round(float(item.get("final_score", item.get("score", 0.0))), 2)

        meta = f"[{mem_type}]" if mem_type else ""
        date = f" ({ts})" if ts else ""
        lines.append(f"{i}. {meta}{date} {content.strip()} (score={score})")

    lines.append("=========================")
    return "\n".join(lines)


# Prompt

SYSTEM_PROMPT = """Bạn là trợ lý AI thông minh với trí nhớ dài hạn. Hãy trả lời câu hỏi dựa trên:

1. **Tài liệu tham khảo** (RAG context):
{rag_context}

2. **Lịch sử hội thoại gần đây**:
{short_term}

3. **Bộ nhớ dài hạn liên quan**:
{long_term}

Nếu không tìm thấy thông tin liên quan, hãy nói rõ. Trả lời bằng tiếng Việt, ngắn gọn và chính xác."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{query}"),
])


# Agent

from app.config import RECALL_LIMIT, MEMORY_IMPORTANCE

class RAGAgent:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.reranker = RerankerService()
        self.short_memory = ShortTermMemoryService()
        try:
            self.long_memory = _build_core()
            self.long_memory.start_consolidation_scheduler()
        except Exception as e:
            print(f"FAILED\n[Cảnh báo] Long-term memory không khởi tạo được: {e}")
            print("Agent sẽ thực thi nhưng không có bộ nhớ dài hạn.\n")
            self.long_memory = None
        self.llm = get_llm()
        self._chain = self._build_chain()
        print("Agent khởi tạo thành công.\n")

    def _build_chain(self):
        return PROMPT | self.llm | StrOutputParser()

    def _retrieve_rag(self, query: str, user_id: str) -> list:
        """Truy xuất các ngữ cảnh liên quan đến query."""
        raw = self.vector_store.search_hybrid(query, user_id=user_id, k=20)
        return self.reranker.rerank(query=query, documents=raw, top_k=5)

    def _retrieve_short_term(self, tenant_id: str, user_id: str) -> list:
        """Truy xuất cuộc hội thoại gần đây, scoped theo tenant + user."""
        return self.short_memory.get_history(tenant_id, user_id, limit=20)

    def _retrieve_long_term(self, query: str, tenant_id: str, user_id: str) -> list[dict]:
        """Truy xuất các ký ức liên quan đến query, scoped theo tenant + user."""
        if not query.strip():
            return []

        self.graph = self.long_memory.get_memory_graph()
        self.qdrant = self.long_memory.get_qdrant_client()
        if self.graph is None and self.qdrant is None:
            return []

        from app.longtermmemory.search.runtime_recall_helpers import (
            _graph_keyword_search,
            _vector_search,
        )
        from app.longtermmemory.api.recall import _dedupe_results

        seen: set[str] = set()
        results: list[dict] = []

        # Vector search
        if self.qdrant is not None:
            vec_results = _vector_search(
                self.qdrant,
                self.graph,
                query,
                None,         
                RECALL_LIMIT,
                seen,
                tenant_id=tenant_id,
                user_id=user_id,
            )
            results.extend(vec_results)

        # Keyword search 
        if self.graph is not None:
            remaining = max(0, RECALL_LIMIT - len(results))
            if remaining:
                kw_results = _graph_keyword_search(
                    self.graph, query, remaining, seen,
                    tenant_id=tenant_id,
                    user_id=user_id,
                )
                results.extend(kw_results)

        deduped, _ = _dedupe_results(results)

        # Sắp xếp theo final_score nếu có
        deduped.sort(key=lambda r: -float(r.get("final_score", r.get("score", 0.0))))
        return deduped[:RECALL_LIMIT]
    
    def _should_store(self, query: str, answer: str) -> bool:
        """Lưu nếu cặp hội thoại đủ dài và có nội dung thực chất."""
        content = query + answer
        if len(content) < 40:
            return False
        return True
    
    def _format_memory_content(self, query: str, answer: str) -> str:
        return f"User: {query.strip()}\nAssistant: {answer.strip()}"

    def _save_memory(self, tenant_id: str, user_id: str, session_id: str, query: str, answer: str, tags: list[str] | None = None) -> str | None:
        # Short-term: lưu cặp Q&A vào Redis
        self.short_memory.add_msg(tenant_id, user_id, "user", query)
        self.short_memory.add_msg(tenant_id, user_id, "assistant", answer)

        # Long-term: lưu vào Automem (Qdrant + Falkor DB)
        if not self._should_store(query, answer):
            logger.warning("Hội thoại không đủ dài. Bỏ qua lưu bộ nhớ.")
            return None

        if self.graph is None:
            logger.warning("FalkorDB không khả dụng, bỏ qua lưu bộ nhớ.")
            return None
        
        content = self._format_memory_content(query, answer)
        
        import json as _json
        from app.longtermmemory.utils.time import utc_now
        from app.longtermmemory.utils.tags import _compute_tag_prefixes

        memory_id = str(uuid.uuid4())
        memory_type, confidence = self.long_memory.memory_classify(content)
        all_tags = list(tags or []) + [f"session:{session_id}"]
        tags_lower = [t.strip().lower() for t in all_tags if t.strip()]
        tag_prefixes = _compute_tag_prefixes(tags_lower)
        now = utc_now()

        try:
            self.graph.query(
                """
                MERGE (m:Memory {id: $id})
                SET m.content      = $content,
                    m.timestamp    = $timestamp,
                    m.importance   = $importance,
                    m.tags         = $tags,
                    m.tag_prefixes = $tag_prefixes,
                    m.type         = $type,
                    m.confidence   = $confidence,
                    m.updated_at   = $timestamp,
                    m.last_accessed = $timestamp,
                    m.metadata     = $metadata,
                    m.processed    = false,
                    m.tenant_id    = $tenant_id,
                    m.user_id      = $user_id
                """,
                {
                    "id": memory_id,
                    "content": content,
                    "timestamp": now,
                    "importance": MEMORY_IMPORTANCE,
                    "tags": all_tags,
                    "tag_prefixes": tag_prefixes,
                    "type": memory_type,
                    "confidence": confidence,
                    "metadata": _json.dumps({"session": session_id}),
                    "tenant_id": tenant_id,
                    "user_id": user_id,
                },
            )
        except Exception:
            logger.exception("Lỗi khi lưu memory vào FalkorDB")
            return None

        # Enqueue embedding async
        self.long_memory.enqueue_embedding(memory_id, content)
        # Enqueue enrichment async
        self.long_memory.enqueue_enrichment(memory_id)

        return memory_id

    def ask(self, query: str, tenant_id: str, user_id: str, session_id: str) -> str:
        # 1. Song song: RAG + short-term + long-term
        rag_chunks   = self._retrieve_rag(query, user_id)
        short_hist   = self._retrieve_short_term(tenant_id, user_id)
        long_mems    = self._retrieve_long_term(query, tenant_id, user_id)

        # 2. Format context
        rag_ctx   = _format_rag_context(rag_chunks)
        short_ctx = _format_short_term(short_hist)
        long_ctx  = _format_long_term(long_mems)

        # 3. Gọi LLM
        answer = self._chain.invoke({
            "query": query,
            "rag_context": rag_ctx,
            "short_term": short_ctx,
            "long_term": long_ctx,
        })

        # 4. Lưu Q&A vào memory
        try:
            mem_id = self._save_memory(tenant_id, user_id, session_id, query, answer, tags=["chat"])
            if mem_id:
                logger.debug("Stored memory %s", mem_id)
        except Exception:
            logger.exception("Lưu memory thất bại")

        return answer