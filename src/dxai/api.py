from dataclasses import asdict
from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from dxai.config import settings

app = FastAPI(title="Delivery Experience AI", version="0.1.0")


class OrderFeatures(BaseModel):
    delivered: int = 1
    delivery_gap_days: float = Field(
        description="Dias entre a entrega (ou hoje) e a data prometida; positivo = atraso."
    )
    delivery_days: float
    promised_days: float
    approval_hours: float | None = None
    carrier_days: float | None = None
    n_items: int = 1
    n_products: int = 1
    n_sellers: int = 1
    price_total: float
    freight_total: float
    weight_total_g: float | None = None
    customer_state: str | None = None
    seller_state: str | None = None
    category: str | None = None
    purchase_month: int | None = None
    purchase_dow: int | None = None
    seller_prior_reviews: float = 0
    seller_prior_bad_rate: float = 0.13


class SentimentRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    k: int = Field(default=settings.retrieval_k, ge=1, le=30)
    category: str | None = None
    customer_state: str | None = None
    late: int | None = None


@lru_cache
def _risk_model():
    from dxai.models import risk

    return risk.load()


@lru_cache
def _sentiment_model():
    from dxai.models.sentiment import SentimentModel

    return SentimentModel()


@lru_cache
def _qa(mode: str):
    from dxai.rag.chain import ReviewQA, build_llm, llm_available
    from dxai.rag.retriever import ReviewRetriever

    retriever = ReviewRetriever(index=_index(), embeddings=_embeddings(), mode=mode)
    return ReviewQA(retriever, build_llm() if llm_available() else None)


@lru_cache
def _index():
    from dxai.rag.index import ReviewIndex

    return ReviewIndex.load()


@lru_cache
def _embeddings():
    from dxai.rag.index import SentenceTransformerEmbeddings

    return SentenceTransformerEmbeddings()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "artifacts": {
            "risk_model": (settings.artifacts_dir / "risk_model.joblib").exists(),
            "sentiment_model": (settings.artifacts_dir / "sentiment_bertimbau").exists(),
            "review_index": (settings.artifacts_dir / "review_index").exists(),
        },
    }


@app.post("/risk")
def risk_score(orders: list[OrderFeatures]):
    from dxai.models import risk

    frame = pd.DataFrame([o.model_dump() for o in orders])
    frame["late"] = (frame["delivery_gap_days"] > 0).astype(int)
    frame["freight_ratio"] = frame["freight_total"] / frame["price_total"].where(frame["price_total"] > 0)
    frame["same_state"] = (frame["customer_state"] == frame["seller_state"]).astype(int)
    probs = risk.predict(_risk_model(), frame)
    return [{"bad_review_probability": round(float(p), 4)} for p in probs]


@app.post("/sentiment")
def sentiment(request: SentimentRequest):
    return _sentiment_model().predict(request.texts)


@app.post("/ask")
def ask(request: AskRequest):
    filters = {
        k: v
        for k, v in {
            "category": request.category,
            "customer_state": request.customer_state,
            "late": request.late,
        }.items()
        if v is not None
    }
    try:
        result = _qa(request.mode).ask(request.question, filters=filters, k=request.k)
    except FileNotFoundError as exc:
        raise HTTPException(503, "Índice não encontrado. Rode `dxai build-index`.") from exc
    return asdict(result)
