import torch
from typing import List, Any
from transformers import AutoModelForSequenceClassification, XLMRobertaTokenizer
from app.config import NAME_RERANKER_MODEL, MODEL_CACHE_DIR

class RerankerService:
    def __init__(self, model_name = NAME_RERANKER_MODEL, cache_folder = MODEL_CACHE_DIR):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = XLMRobertaTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_folder
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            cache_dir=cache_folder
        ).to(self.device)
        self.model.eval()

        print(f"Tải thành công model {model_name}.\n")

    def rerank(self, query: str, documents: List[Any], top_k: int = 5) -> List[Any]:
        """
        Chấm điểm lại danh sách documents dựa trên query.
        
        Args:
            query: Câu hỏi người dùng.
            documents: Danh sách kết quả trả về từ Qdrant (ScoredPoint).
            top_k: Số lượng kết quả tốt nhất muốn giữ lại.
        
        Returns:
            Danh sách documents đã được sắp xếp lại và cắt top_k.
        """
        if not documents:
            return []

        pairs = []
        valid_docs = []

        for doc in documents:
            content = doc.payload.get('content')
            if content:
                pairs.append([query, content])
                valid_docs.append(doc)
        
        if not pairs:
            return []

        with torch.no_grad():
            inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=2304).to(self.device)
            scores = self.model(**inputs, return_dict=True).logits.view(-1, ).float()

        scores = scores.tolist()

        results = []
        for doc, score in zip(valid_docs, scores):
            doc.score = score
            results.append(doc)

        results.sort(key=lambda x: x.score, reverse=True)

        return results[:top_k]