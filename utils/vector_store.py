import os
import pickle
import faiss
import numpy as np

from config import INDEX_FILE, META_FILE
from utils.embedder import embed_texts, embed_query


class VectorStore:
    def __init__(self):
        self.index = None
        self.metadata = []  # list of chunk dicts, same order as vectors in index
        self._load_if_exists()

    def _load_if_exists(self):
        if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
            self.index = faiss.read_index(INDEX_FILE)
            with open(META_FILE, "rb") as f:
                self.metadata = pickle.load(f)

    def build_or_update(self, chunks):
        """
        chunks: [{"text": str, "source": str, "page": int, "chunk_id": int}, ...]
        Embeds and adds to the FAISS index (creates index if none exists).
        """
        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        vectors = embed_texts(texts).astype("float32")
        faiss.normalize_L2(vectors)  # normalize for cosine similarity via inner product

        dim = vectors.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)

        self.index.add(vectors)
        self.metadata.extend(chunks)
        self._save()

    def search(self, query, top_k):
        if self.index is None or self.index.ntotal == 0:
            return []

        q_vector = embed_query(query).astype("float32").reshape(1, -1)
        faiss.normalize_L2(q_vector)

        scores, indices = self.index.search(q_vector, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.metadata[idx]
            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
                "score": float(score)
            })
        return results

    def _save(self):
        faiss.write_index(self.index, INDEX_FILE)
        with open(META_FILE, "wb") as f:
            pickle.dump(self.metadata, f)

    def clear(self):
        self.index = None
        self.metadata = []
        for f in (INDEX_FILE, META_FILE):
            if os.path.exists(f):
                os.remove(f)

    def is_empty(self):
        return self.index is None or self.index.ntotal == 0


# Singleton instance shared across the app
_store = None


def get_vector_store():
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
