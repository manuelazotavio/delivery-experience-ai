import json

import pandas as pd
import streamlit as st

from dxai.config import settings

st.set_page_config(page_title="Delivery Experience AI", layout="wide")


@st.cache_resource
def qa(mode: str):
    from dxai.rag.chain import ReviewQA, build_llm, llm_available
    from dxai.rag.index import ReviewIndex, SentenceTransformerEmbeddings
    from dxai.rag.retriever import ReviewRetriever

    retriever = ReviewRetriever(
        index=ReviewIndex.load(), embeddings=SentenceTransformerEmbeddings(), mode=mode
    )
    return ReviewQA(retriever, build_llm() if llm_available() else None)


@st.cache_resource
def sentiment_model():
    from dxai.models.sentiment import SentimentModel

    return SentimentModel()


def report(name: str) -> dict | None:
    path = settings.reports_dir / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.title("Delivery Experience AI")
st.caption("Avaliações reais de um marketplace brasileiro (Olist, 2016–2018).")

ask_tab, sentiment_tab, metrics_tab = st.tabs(["Perguntar às avaliações", "Sentimento", "Métricas"])

with ask_tab:
    question = st.text_input(
        "Pergunta", "Quais são as principais reclamações de quem recebeu o pedido atrasado?"
    )
    c1, c2, c3, c4 = st.columns(4)
    mode = c1.selectbox("Busca", ["hybrid", "dense", "bm25"])
    k = c2.slider("Evidências", 4, 20, 8)
    state = c3.text_input("UF do cliente", "")
    late = c4.selectbox("Pedido atrasado?", ["qualquer", "sim", "não"])
    if st.button("Perguntar", type="primary"):
        filters = {"customer_state": state.upper() or None, "late": {"sim": 1, "não": 0}.get(late)}
        filters = {key: value for key, value in filters.items() if value is not None}
        with st.spinner("Buscando evidências..."):
            result = qa(mode).ask(question, filters=filters, k=k)
        if result.mode == "evidence_only":
            st.info("Sem ANTHROPIC_API_KEY: mostrando só as evidências recuperadas.")
        st.markdown(result.answer)
        for finding in result.findings:
            st.markdown(f"- {finding['claim']} `{', '.join(finding['citations'])}`")
        if result.suggested_actions:
            st.subheader("Ações sugeridas")
            for action in result.suggested_actions:
                st.markdown(f"- {action}")
        st.subheader("Validação das citações")
        st.json(result.validation)
        st.subheader("Evidências")
        st.dataframe(
            pd.DataFrame(result.evidence)[
                ["key", "review_score", "late", "category", "customer_state", "text"]
            ],
            use_container_width=True,
            hide_index=True,
        )

with sentiment_tab:
    text = st.text_area("Avaliação", "Produto bom, mas chegou com 10 dias de atraso e ninguém respondeu.")
    if st.button("Classificar"):
        st.json(sentiment_model().predict([text])[0])

with metrics_tab:
    for name in ("risk_model", "sentiment_tfidf", "sentiment_bertimbau", "retrieval_eval"):
        data = report(name)
        if data:
            st.subheader(name)
            st.json(data, expanded=False)
