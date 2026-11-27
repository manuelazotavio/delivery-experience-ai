from dxai.rag.retriever import ReviewRetriever, reciprocal_rank_fusion


def test_rrf_rewards_documents_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])
    assert max(fused, key=fused.get) in (1, 2)
    assert fused[2] > fused[3]
    assert fused[2] > fused[4]


def test_bm25_finds_lexical_match(index, embeddings):
    retriever = ReviewRetriever(index=index, embeddings=embeddings, mode="bm25", k=2)
    docs = retriever.search("embalagem quebrada")
    assert docs[0].metadata["review_id"] == "r-f"


def test_hybrid_returns_k_unique_documents(index, embeddings):
    retriever = ReviewRetriever(index=index, embeddings=embeddings, mode="hybrid", k=3)
    docs = retriever.search("entrega atrasada prazo")
    ids = [d.metadata["review_id"] for d in docs]
    assert len(ids) == len(set(ids)) == 3
    assert {"r-a", "r-b"} & set(ids)


def test_filters_are_applied_before_ranking(index, embeddings):
    retriever = ReviewRetriever(index=index, embeddings=embeddings, mode="dense", k=10)
    docs = retriever.search("produto", filters={"customer_state": "SP", "max_score": 2})
    assert [d.metadata["review_id"] for d in docs] == ["r-a"]
    assert retriever.search("produto", filters={"customer_state": "AM"}) == []


def test_retriever_is_a_langchain_runnable(index, embeddings):
    retriever = ReviewRetriever(index=index, embeddings=embeddings, k=2)
    docs = retriever.invoke("recomendo a loja")
    assert len(docs) == 2
    assert docs[0].id == docs[0].metadata["review_id"]
