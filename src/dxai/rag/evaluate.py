import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dxai.config import settings
from dxai.rag.index import ReviewIndex
from dxai.rag.retriever import ReviewRetriever


@dataclass(frozen=True)
class EvalQuery:
    query: str
    description: str
    relevant: Callable[[pd.DataFrame], pd.Series]


QUERIES = [
    EvalQuery(
        "o produto não chegou e passou do prazo de entrega",
        "pedido entregue depois do prazo",
        lambda m: m["late"] == 1,
    ),
    EvalQuery(
        "entrega atrasada, até agora estou esperando",
        "pedido entregue depois do prazo",
        lambda m: m["late"] == 1,
    ),
    EvalQuery(
        "chegou muito antes do prazo previsto, entrega super rápida",
        "entregue 7+ dias antes da estimativa e nota >= 4",
        lambda m: (m["delivery_gap_days"] <= -7) & (m["review_score"] >= 4),
    ),
    EvalQuery(
        "comprei dois produtos e só recebi um, pedido veio incompleto",
        "pedido com 2+ itens e nota <= 2",
        lambda m: (m["n_items"] >= 2) & (m["review_score"] <= 2),
    ),
    EvalQuery(
        "péssimo, não recomendo essa loja para ninguém",
        "nota 1",
        lambda m: m["review_score"] == 1,
    ),
    EvalQuery(
        "excelente, recomendo, tudo perfeito",
        "nota 5",
        lambda m: m["review_score"] == 5,
    ),
    EvalQuery(
        "produto de qualidade ruim, diferente do anunciado",
        "nota <= 2",
        lambda m: m["review_score"] <= 2,
    ),
]


def precision_at_k(retriever: ReviewRetriever, query: EvalQuery, k: int) -> float:
    docs = retriever.search(query.query, k=k)
    if not docs:
        return 0.0
    relevant = query.relevant(retriever.index.meta).to_numpy()
    ids = retriever.index.meta["review_id"].to_numpy()
    lookup = dict(zip(ids, relevant))
    return float(np.mean([lookup[d.metadata["review_id"]] for d in docs]))


def run(index: ReviewIndex, embeddings, k: int = 10) -> dict:
    retrievers = {
        mode: ReviewRetriever(index=index, embeddings=embeddings, mode=mode)
        for mode in ("bm25", "dense", "hybrid")
    }
    rows = []
    for q in QUERIES:
        base_rate = float(q.relevant(index.meta).mean())
        row = {"query": q.query, "relevance": q.description, "base_rate": round(base_rate, 3)}
        for mode, retriever in retrievers.items():
            row[f"p@{k}_{mode}"] = round(precision_at_k(retriever, q, k), 3)
        rows.append(row)
    table = pd.DataFrame(rows)
    summary = {
        "k": k,
        "corpus_size": index.size,
        "mean_base_rate": round(float(table["base_rate"].mean()), 3),
        **{f"mean_p@{k}_{m}": round(float(table[f"p@{k}_{m}"].mean()), 3) for m in retrievers},
    }
    payload = {"summary": summary, "queries": rows}
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "retrieval_eval.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload
