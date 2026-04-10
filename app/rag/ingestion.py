from pathlib import Path
from app.rag.qdrant_store import VectorStoreService
from app.rag.chunking import ChunkingService
from app.rag.ocr import OCRService

"""
Hệ thống upload tài liệu:
- Input: File tài liệu đầu vào (PDF)
- Output: Data Point được lưu trữ trên Qdrant

Luồng hoạt động:
    1. OCR tài liệu:
    Input File (PDF) -> OCR Model -> Output File (MD)
    2. Chia docs thành các chunk. Kết hợp Struct + Semantic Chunking:
    Output File (MD) -> Text -> Chunking -> List Chunks
    3. Chuyển các chunks từ dạng văn bản sang embedding:
    List Chunks -> Embedding Model -> Dense Vector (1024 Dimension) + Sparse Vector (Any Dimention)
    4. Insert vào Qdrant DB
"""

class IngestionService:
    def __init__(self):
        self.qdrant_client = VectorStoreService()
        self.chunking_client = ChunkingService()
        self.ocr_client = OCRService()

    def process_file_upload(self, user_id, path_input_file):
        file_name = Path(path_input_file).name
        # 1. Input data (PDF) -> OCR Model -> Output data (MD)
        content = self.ocr_client.processing_data(path_input_file)

        # 2. Output data (MD) -> Chunking -> List chunks
        chunks = self.chunking_client.process_hybrid_splitting(content, user_id, file_name)

        # 3. List chunks -> Embedding -> Dense Vector + Sparse Vector -> Insert to Qdrant DB
        self.qdrant_client.add_chunks(chunks)

        self.qdrant_client.optimize_indexing()

        print("Quá trình upload hoàn tất")
    
inges_client = IngestionService()