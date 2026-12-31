import os

import faiss
import numpy as np

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()


class VectorStore:

    def __init__(self):
        token = os.getenv("HF_TOKEN")

        if not token:
            raise ValueError(
                "HF_TOKEN is missing from environment variables."
            )

        self.model_name = os.getenv(
            "HF_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.client = InferenceClient(
            provider="hf-inference",
            api_key=token,
            timeout=120
        )

        self.index = None
        self.chunks = []

    def get_embeddings(self, texts):
        """
        Generate embeddings using a hosted API.
        """

        vectors = []

        # Small batches reduce request size.
        for start in range(0, len(texts), 8):

            batch = texts[start:start + 8]

            result = self.client.feature_extraction(
                batch,
                model=self.model_name
            )

            array = np.asarray(
                result,
                dtype=np.float32
            )

            if array.ndim != 2:
                raise ValueError(
                    "Embedding API returned an unexpected shape."
                )

            if array.shape[0] != len(batch):
                raise ValueError(
                    "Embedding count does not match input count."
                )

            vectors.append(array)

        embeddings = np.vstack(vectors)

        if not np.isfinite(embeddings).all():
            raise ValueError("Invalid embedding values returned.")

        faiss.normalize_L2(embeddings)

        return embeddings

    def build(self, chunks):

        if not chunks:
            raise ValueError("No document chunks provided.")

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.get_embeddings(texts)

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.chunks = chunks

    def search(self, question, top_k=4):

        if self.index is None:
            return []

        if top_k <= 0:
            return []

        query = self.get_embeddings([question])

        if query.shape[1] != self.index.d:
            raise ValueError(
                "Query embedding dimension does not match the index."
            )

        k = min(top_k, len(self.chunks))

        scores, indices = self.index.search(
            query,
            k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index >= 0:
                results.append({
                    **self.chunks[index],
                    "score": float(score)
                })

        return results