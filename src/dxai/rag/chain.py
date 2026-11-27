import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from dxai.config import settings
from dxai.rag.retriever import ReviewRetriever


class Finding(BaseModel):
    claim: str = Field(description="Uma afirmação curta sustentada pelas avaliações.")
    citations: list[str] = Field(
        description="Chaves das avaliações que sustentam a afirmação, ex.: ['r1', 'r4']."
    )


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Resposta direta à pergunta, em português, citando chaves [rN].")
    findings: list[Finding] = Field(description="Afirmações principais, cada uma com as evidências.")
    suggested_actions: list[str] = Field(
        description="Ações operacionais concretas sugeridas pelas evidências."
    )
    insufficient_evidence: bool = Field(description="True se as avaliações não bastam para responder.")


SYSTEM_PROMPT = """Você é analista de experiência do cliente de um marketplace com entrega.
Responda à pergunta usando apenas as avaliações de clientes fornecidas no contexto.

Regras:
- Toda afirmação precisa citar ao menos uma avaliação pela chave, no formato [r3].
- Use só as chaves que aparecem no contexto.
- As avaliações foram recuperadas por busca e não são uma amostra representativa. Não transforme
  contagens do contexto em percentuais da base inteira; use as estatísticas da seção "Resumo" apenas
  para descrever as avaliações recuperadas.
- Se o contexto não responde à pergunta, marque insufficient_evidence e diga o que falta.
- Seja objetivo: responda em até 6 frases e sugira até 3 ações."""

HUMAN_PROMPT = """Pergunta: {question}

Resumo das avaliações recuperadas:
{stats}

Avaliações:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])

CITATION_PATTERN = re.compile(r"\br(\d+)\b")


@dataclass
class AskResult:
    question: str
    answer: str
    findings: list[dict]
    suggested_actions: list[str]
    insufficient_evidence: bool
    evidence: list[dict]
    stats: dict
    validation: dict
    mode: str
    filters: dict = field(default_factory=dict)


def citation_keys(docs: list[Document]) -> dict[str, Document]:
    return {f"r{i}": doc for i, doc in enumerate(docs, start=1)}


def format_context(docs: list[Document]) -> str:
    lines = []
    for key, doc in citation_keys(docs).items():
        m = doc.metadata
        late = "sim" if m.get("late") else "não"
        lines.append(
            f"[{key}] nota {m.get('review_score')} | atrasou: {late} | categoria: {m.get('category') or 'n/d'}"
            f" | UF: {m.get('customer_state')} | {m.get('review_creation_date')}\n{doc.page_content}"
        )
    return "\n\n".join(lines)


def evidence_stats(docs: list[Document]) -> dict:
    if not docs:
        return {"n": 0}
    scores = [d.metadata.get("review_score") for d in docs]
    categories = Counter(d.metadata.get("category") or "n/d" for d in docs)
    return {
        "n": len(docs),
        "nota_media": round(sum(scores) / len(scores), 2),
        "notas_1_ou_2": sum(s <= 2 for s in scores),
        "pedidos_atrasados": sum(bool(d.metadata.get("late")) for d in docs),
        "categorias_mais_frequentes": dict(categories.most_common(3)),
    }


def _format_stats(stats: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in stats.items())


def validate(answer: GroundedAnswer, docs: list[Document]) -> tuple[list[dict], dict]:
    keys = citation_keys(docs)
    findings, unknown, unsupported = [], set(), []
    for finding in answer.findings:
        cited = [c.strip("[] ") for c in finding.citations]
        valid = [c for c in cited if c in keys]
        unknown.update(c for c in cited if c not in keys)
        if not valid:
            unsupported.append(finding.claim)
            continue
        findings.append(
            {
                "claim": finding.claim,
                "review_ids": [keys[c].metadata["review_id"] for c in valid],
                "citations": valid,
                "quotes": [keys[c].page_content[:240] for c in valid],
            }
        )
    in_text = {f"r{n}" for n in CITATION_PATTERN.findall(answer.answer)}
    unknown.update(in_text - set(keys))
    cited_docs = {c for f in findings for c in f["citations"]} | (in_text & set(keys))
    report = {
        "grounded_findings": len(findings),
        "unsupported_findings": unsupported,
        "unknown_citations": sorted(unknown),
        "evidence_used": len(cited_docs),
        "evidence_retrieved": len(docs),
        "answer_has_citations": bool(in_text & set(keys)),
    }
    return findings, report


def build_llm(model: str | None = None, effort: str | None = None) -> Runnable:
    from langchain_anthropic import ChatAnthropic

    llm = ChatAnthropic(
        model=model or settings.llm_model,
        max_tokens=16000,
        effort=effort or settings.llm_effort,
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )
    return llm.with_structured_output(GroundedAnswer, method="json_schema")


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _evidence_only(docs: list[Document], stats: dict) -> GroundedAnswer:
    keys = list(citation_keys(docs))
    if not docs:
        return GroundedAnswer(
            answer="Nenhuma avaliação encontrada.",
            findings=[],
            suggested_actions=[],
            insufficient_evidence=True,
        )
    top = ", ".join(f"[{k}]" for k in keys[:3])
    answer = (
        f"Modo sem LLM: {stats['n']} avaliações recuperadas, nota média {stats['nota_media']}, "
        f"{stats['pedidos_atrasados']} delas de pedidos atrasados. Evidências mais relevantes: {top}."
    )
    findings = [
        Finding(claim=docs[i].page_content[:160], citations=[keys[i]]) for i in range(min(3, len(docs)))
    ]
    return GroundedAnswer(answer=answer, findings=findings, suggested_actions=[], insufficient_evidence=False)


class ReviewQA:
    def __init__(self, retriever: ReviewRetriever, llm: Runnable | None = None):
        self.retriever = retriever
        self.llm = llm
        self.chain = PROMPT | llm if llm is not None else None

    def ask(self, question: str, filters: dict[str, Any] | None = None, k: int | None = None) -> AskResult:
        docs = self.retriever.search(question, filters=filters, k=k)
        stats = evidence_stats(docs)
        if self.chain is None or not docs:
            answer, mode = _evidence_only(docs, stats), "evidence_only"
        else:
            answer = self.chain.invoke(
                {"question": question, "stats": _format_stats(stats), "context": format_context(docs)}
            )
            mode = "llm"
        findings, report = validate(answer, docs)
        evidence = [
            {"key": key, "text": d.page_content, **d.metadata} for key, d in citation_keys(docs).items()
        ]
        return AskResult(
            question=question,
            answer=answer.answer,
            findings=findings,
            suggested_actions=answer.suggested_actions,
            insufficient_evidence=answer.insufficient_evidence,
            evidence=evidence,
            stats=stats,
            validation=report,
            mode=mode,
            filters=filters or {},
        )
