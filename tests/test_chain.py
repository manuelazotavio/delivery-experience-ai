from langchain_core.runnables import RunnableLambda

from dxai.rag.chain import Finding, GroundedAnswer, ReviewQA, format_context
from dxai.rag.retriever import ReviewRetriever


def fake_llm(answer: GroundedAnswer):
    captured = {}

    def respond(prompt_value):
        captured["messages"] = prompt_value.to_messages()
        return answer

    return RunnableLambda(respond), captured


def test_context_uses_short_citation_keys(index, embeddings):
    docs = ReviewRetriever(index=index, embeddings=embeddings, k=2).search("atraso")
    context = format_context(docs)
    assert context.startswith("[r1] nota")
    assert "[r2]" in context


def test_validation_drops_citations_outside_the_context(index, embeddings):
    answer = GroundedAnswer(
        answer="Clientes reclamam de atraso [r1] e de falta de resposta [r2]. Também citam [r99].",
        findings=[
            Finding(claim="Atrasos geram notas baixas", citations=["r1", "r2"]),
            Finding(claim="Afirmação inventada", citations=["r42"]),
        ],
        suggested_actions=["Avisar o cliente antes do prazo estourar"],
        insufficient_evidence=False,
    )
    llm, captured = fake_llm(answer)
    retriever = ReviewRetriever(index=index, embeddings=embeddings, k=3)
    result = ReviewQA(retriever, llm).ask("Por que clientes reclamam de atraso?")

    assert result.mode == "llm"
    assert len(result.findings) == 1
    assert result.findings[0]["review_ids"] == [
        result.evidence[0]["review_id"],
        result.evidence[1]["review_id"],
    ]
    assert result.validation["unsupported_findings"] == ["Afirmação inventada"]
    assert result.validation["unknown_citations"] == ["r42", "r99"]
    assert result.validation["answer_has_citations"]
    assert "Por que clientes reclamam de atraso?" in captured["messages"][1].content


def test_evidence_only_mode_without_llm(index, embeddings):
    retriever = ReviewRetriever(index=index, embeddings=embeddings, k=3)
    result = ReviewQA(retriever, llm=None).ask("entrega atrasada")
    assert result.mode == "evidence_only"
    assert result.stats["n"] == 3
    assert all(f["review_ids"] for f in result.findings)


def test_no_documents_means_insufficient_evidence(index, embeddings):
    llm, _ = fake_llm(
        GroundedAnswer(answer="x", findings=[], suggested_actions=[], insufficient_evidence=False)
    )
    retriever = ReviewRetriever(index=index, embeddings=embeddings, k=3)
    result = ReviewQA(retriever, llm).ask("entrega", filters={"customer_state": "AM"})
    assert result.insufficient_evidence
    assert result.evidence == []
