from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

_model = None


def get_embedder():
    """Singleton so the model loads into memory only once."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts):
    """texts: list[str] -> numpy array of embeddings"""
    model = get_embedder()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings


def embed_query(query):
    model = get_embedder()
    return model.encode([query], convert_to_numpy=True)[0]
