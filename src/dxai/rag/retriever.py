from typing import Any, Literal

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr
from rank_bm25 import BM25Okapi

from dxai.config import settings
from dxai.rag.index import ReviewIndex, tokenize

Mode = Literal["dense", "bm25", "hybrid"]


FILTER_KEYS = ("category", "customer_state", "sentiment", "late", "min_score", "max_score")


def filter_mask(index: ReviewIndex, filters: dict[str, Any] | None) -> np.ndarray:
    meta = index.meta
    mask = np.ones(len(meta), dtype=bool)
    if not filters:
        return mask
    for key in ("category", "customer_state", "sentiment"):
        if filters.get(key):
            mask &= (meta[key] == filters[key]).to_numpy()
    if filters.get("late") is not None:
        mask &= (meta["late"] == int(filters["late"])).to_numpy()
    if filters.get("min_score") is not None:
        mask &= (meta["review_score"] >= filters["min_score"]).to_numpy()
    if filters.get("max_score") is not None:
        mask &= (meta["review_score"] <= filters["max_score"]).to_numpy()
    return mask


def reciprocal_rank_fusion(rankings: list[np.ndarray], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking):
            fused[int(position)] = fused.get(int(position), 0.0) + 1.0 / (k + rank + 1)
    return fused


class ReviewRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: ReviewIndex
    embeddings: Any
    mode: Mode = "hybrid"
    k: int = Field(default_factory=lambda: settings.retrieval_k)
    candidates: int = 100
    filters: dict[str, Any] | None = None
    _bm25: BM25Okapi = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._bm25 = BM25Okapi(self.index.tokens)

    def _dense_ranking(self, query: str, mask: np.ndarray) -> np.ndarray:
        scores = self.index.vectors @ np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        scores = np.where(mask, scores, -np.inf)
        return np.argsort(-scores)[: min(self.candidates, int(mask.sum()))]

    def _bm25_ranking(self, query: str, mask: np.ndarray) -> np.ndarray:
        scores = np.asarray(self._bm25.get_scores(tokenize(query)))
        scores = np.where(mask, scores, -np.inf)
        ranking = np.argsort(-scores)[: min(self.candidates, int(mask.sum()))]
        return ranking[scores[ranking] > 0]

    def search(
        self, query: str, filters: dict[str, Any] | None = None, k: int | None = None
    ) -> list[Document]:
        k = k or self.k
        mask = filter_mask(self.index, filters if filters is not None else self.filters)
        if not mask.any():
            return []
        if self.mode == "dense":
            ranked = [(int(p), None) for p in self._dense_ranking(query, mask)[:k]]
        elif self.mode == "bm25":
            ranked = [(int(p), None) for p in self._bm25_ranking(query, mask)[:k]]
        else:
            fused = reciprocal_rank_fusion(
                [self._dense_ranking(query, mask), self._bm25_ranking(query, mask)]
            )
            ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [self.index.document(position, score) for position, score in ranked]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.search(query)
