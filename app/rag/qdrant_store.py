from typing import List, Dict, Optional
from qdrant_client import QdrantClient, models
from app.rag.embedder import DenseEmbedding, SparseEmbedding
from app.config import QDRANT_URL, QDRANT_COLLECTION, DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, EMBEDDING_DIMENSION, QDRANT_SHARD_NUMBER
import uuid
import hashlib

COLLECTION_NAME = QDRANT_COLLECTION
DENSE_DIMENSION = EMBEDDING_DIMENSION

class VectorStoreService:
    def __init__(self, shard_number: int = QDRANT_SHARD_NUMBER):
        self.client = QdrantClient(url=QDRANT_URL)
        self.collection_name = COLLECTION_NAME
        self.dense_vector = DENSE_VECTOR_NAME
        self.sparse_vector = SPARSE_VECTOR_NAME
        self.vector_size = DENSE_DIMENSION
        self.shard_number = shard_number
        
        self._ensure_collection()

    def _ensure_collection(self):
        """Tạo collection hỗ trợ cả Dense và Sparse vector, tối ưu cho Upload."""

        if not self.client.collection_exists(self.collection_name):
            print(f"Tạo mới collection '{self.collection_name}' trong Qdrant...")
            # Create collection
            self.client.create_collection(
                collection_name=self.collection_name,
                
                # Create dense - vertor
                vectors_config={
                    self.dense_vector: models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                        on_disk=True
                    )
                },
                
                # Create sparse - vector
                sparse_vectors_config={
                    self.sparse_vector: models.SparseVectorParams(
                        index=models.SparseIndexParams(
                            on_disk=True, 
                        )
                    )
                },
                # Tạm tắt Indexing HNSW để tăng tốc độ upload
                hnsw_config=models.HnswConfigDiff(m=0),
                # Phân mảnh 
                shard_number=self.shard_number
            )
            
            # Create Payload Indexes for user_id, file_name fields 
            try:
                self.client.create_payload_index(self.collection_name, "user_id", models.PayloadSchemaType.KEYWORD)
                self.client.create_payload_index(self.collection_name, "file_name", models.PayloadSchemaType.KEYWORD)
            except Exception:
                pass
    
    def optimize_indexing(self):
        """Bật lại Indexing sau khi upload xong để tìm kiếm nhanh hơn."""

        self.client.update_collection(
            collection_name=self.collection_name,
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100)
        )

    # Generate deterministic ID
    def generate_deterministic_id(self, user_id: str, file_name: str, chunk_idx: int) -> str:
        unique_str = f"{user_id}_{file_name}_{chunk_idx}"
        hash_obj = hashlib.md5(unique_str.encode('utf-8'))
        return str(uuid.UUID(hash_obj.hexdigest()))

    # Delete document by user_id and file_name
    def delete_document(self, user_id: str, file_name: str):
        """Xóa toàn bộ chunks của một file cụ thể dựa trên user_id, file_name."""

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
                        models.FieldCondition(key="file_name", match=models.MatchValue(value=file_name)),
                    ]
                )
            )
        )

    # Add chunks to Qdrant
    def add_chunks(self, chunks: List[Dict], batch_size: int = 128):
        """
        Upload chunks theo từng batch nhỏ.
        """
        if not chunks:
            return

        total_chunks = len(chunks)
        
        # BATCHING
        for i in range(0, total_chunks, batch_size):
            batch_chunks = chunks[i : i + batch_size]
            
            try:
                # 1. Lấy text
                texts = [chunk['content'] for chunk in batch_chunks]
                
                # 2. Tạo Dense Vectors
                dense_vectors = DenseEmbedding.embed(texts)

                # 3. Tạo Sparse Vectors
                sparse_vectors = SparseEmbedding.embed(texts)
                
                points = []
                for j, chunk in enumerate(batch_chunks):

                    payload = {
                        "user_id": chunk.get("user_id"),      
                        "file_name": chunk.get("file_name"),              
                        "content": chunk.get("content"),          
                        "metadata": chunk.get("metadata", {})
                    }

                    # Tạo ID cố định
                    global_idx = i + j
                    point_id = self.generate_deterministic_id(
                        payload["user_id"], 
                        payload["file_name"], 
                        global_idx
                    )

                    # Tạo Point
                    points.append(models.PointStruct(
                        id=point_id,
                        vector={
                            self.dense_vector: dense_vectors[j],
                            self.sparse_vector: sparse_vectors[j]
                        },
                        payload=payload
                    ))

                # Upsert Batch
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                
            except Exception as e:
                raise e
        
        print("Quá trình upload hoàn tất.")

    def search_hybrid(self, query: str, user_id: str, k: int = 10, top_k: Optional[int] = None):
        if top_k is not None:
            k = top_k
        
        # Tạo Vector cho câu Query
        dense_vector = DenseEmbedding.get_dense_vector(query)
        
        sparse_vector = SparseEmbedding.get_sparse_vector(query)

        # Cấu hình Prefetch 
        prefetch_limit = k * 2 

        filter_condition = models.Filter(
            must=[
                models.FieldCondition(
                    key="user_id", 
                    match=models.MatchValue(value=user_id)
                ),
            ]
        )

        prefetch_sparse = models.Prefetch(
            query=sparse_vector,
            using=self.sparse_vector,
            limit=prefetch_limit,
            filter=filter_condition
        )

        prefetch_dense = models.Prefetch(
            query=dense_vector,
            using=self.dense_vector,
            limit=prefetch_limit,
            filter=filter_condition
        )

        # Query Fusion
        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[prefetch_sparse, prefetch_dense],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k, 
            with_payload=True,
        )

        return results.points