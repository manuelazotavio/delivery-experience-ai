import json
import re
import unicodedata

import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from dxai.config import settings

METADATA_COLUMNS = [
    "review_id",
    "order_id",
    "review_score",
    "sentiment",
    "category",
    "customer_state",
    "seller_id",
    "late",
    "delivery_gap_days",
    "n_items",
    "review_creation_date",
]

STOPWORDS = set(
    """a ao aos as com da das de do dos e em é na nas no nos o os ou para pela pelo por que se sem um uma
    me meu minha foi era sao são ser esta está estou mas muito mais ja já nao não""".split()
)


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS and len(t) > 1]


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name or settings.embedding_model, device="cpu")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encode(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encode([text])[0].tolist()

    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 1000
        ).astype(np.float32)


class ReviewIndex:
    def __init__(self, meta: pd.DataFrame, vectors: np.ndarray):
        self.meta = meta.reset_index(drop=True)
        self.vectors = vectors
        self.tokens = [tokenize(t) for t in self.meta["text"]]

    @property
    def size(self) -> int:
        return len(self.meta)

    def document(self, position: int, score: float | None = None) -> Document:
        row = self.meta.iloc[position]
        metadata = {k: _plain(row[k]) for k in METADATA_COLUMNS if k in row}
        if score is not None:
            metadata["retrieval_score"] = round(float(score), 5)
        return Document(page_content=row["text"], metadata=metadata, id=str(row["review_id"]))

    @classmethod
    def build(cls, reviews: pd.DataFrame, embeddings: SentenceTransformerEmbeddings) -> "ReviewIndex":
        meta = reviews[["text", *METADATA_COLUMNS]].copy()
        meta["review_creation_date"] = meta["review_creation_date"].astype(str).str[:10]
        return cls(meta, embeddings.encode(meta["text"].tolist()))

    def save(self, directory=None) -> None:
        directory = directory or settings.artifacts_dir / "review_index"
        directory.mkdir(parents=True, exist_ok=True)
        self.meta.to_parquet(directory / "meta.parquet", index=False)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "info.json").write_text(
            json.dumps({"embedding_model": settings.embedding_model, "size": self.size})
        )

    @classmethod
    def load(cls, directory=None) -> "ReviewIndex":
        directory = directory or settings.artifacts_dir / "review_index"
        return cls(pd.read_parquet(directory / "meta.parquet"), np.load(directory / "vectors.npy"))


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value
