import hashlib

import numpy as np
import pandas as pd
import pytest
from langchain_core.embeddings import Embeddings

from dxai.rag.index import ReviewIndex, tokenize


class HashEmbeddings(Embeddings):
    dim = 64

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts):
        return [self._vector(t).tolist() for t in texts]

    def embed_query(self, text):
        return self._vector(text).tolist()

    def encode(self, texts):
        return np.stack([self._vector(t) for t in texts])


REVIEWS = [
    ("r-a", "O produto não chegou e já passou do prazo de entrega", 1, 1, "SP", "bed_bath_table"),
    ("r-b", "Entrega atrasada, ninguém responde o atendimento", 1, 1, "RJ", "bed_bath_table"),
    ("r-c", "Chegou antes do prazo, produto excelente", 5, 0, "SP", "health_beauty"),
    ("r-d", "Recebi só um dos dois produtos do pedido", 2, 0, "MG", "toys"),
    ("r-e", "Ótima qualidade, recomendo a loja", 5, 0, "SP", "toys"),
    ("r-f", "Produto veio quebrado na embalagem", 1, 0, "RJ", "housewares"),
]


@pytest.fixture
def embeddings():
    return HashEmbeddings()


@pytest.fixture
def index(embeddings):
    meta = pd.DataFrame(
        {
            "review_id": [r[0] for r in REVIEWS],
            "text": [r[1] for r in REVIEWS],
            "review_score": [r[2] for r in REVIEWS],
            "late": [r[3] for r in REVIEWS],
            "customer_state": [r[4] for r in REVIEWS],
            "category": [r[5] for r in REVIEWS],
            "order_id": [f"o{i}" for i in range(len(REVIEWS))],
            "sentiment": ["negativo" if r[2] <= 2 else "positivo" for r in REVIEWS],
            "seller_id": "s1",
            "delivery_gap_days": [5.0 if r[3] else -3.0 for r in REVIEWS],
            "n_items": [2 if r[0] == "r-d" else 1 for r in REVIEWS],
            "review_creation_date": "2018-01-01",
        }
    )
    return ReviewIndex(meta, embeddings.encode(meta["text"].tolist()))
