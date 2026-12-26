import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class VectorStore:
    """In-memory cosine-similarity store backed by normalized embeddings."""

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    def build(self, chunks):
        if not chunks:
            raise ValueError("No readable text was found in this PDF.")

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError("The embedding model returned invalid embeddings.")

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        self.index = index
        self.chunks = list(chunks)

    def search(self, question, top_k=4):
        if self.index is None or not self.chunks:
            return []
        if not question.strip():
            return []
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_embedding = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        scores, indices = self.index.search(
            query_embedding, min(top_k, len(self.chunks))
        )

        return [
            {**self.chunks[index], "score": float(score)}
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        ]
