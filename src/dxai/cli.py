import argparse
import json
from dataclasses import asdict

from dxai.config import settings


def _print(payload) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def cmd_prepare(_):
    from dxai.data import prepare

    df = prepare()
    print(f"{len(df)} orders, {int((df['text'].str.len() > 0).sum())} with review text")


def cmd_train_risk(_):
    from dxai.data import load_orders
    from dxai.models import risk

    _print(risk.train(load_orders()))


def cmd_train_baseline(args):
    from dxai.data import load_reviews_with_text
    from dxai.models import sentiment

    result = sentiment.train_baseline(load_reviews_with_text(), args.train_size)
    _print({k: result[k] for k in ("accuracy", "macro_f1", "f1_negativo", "n_train", "n_test")})


def cmd_finetune(args):
    from dxai.data import load_reviews_with_text
    from dxai.models import sentiment

    result = sentiment.finetune(load_reviews_with_text(), train_size=args.train_size, epochs=args.epochs)
    _print({k: result[k] for k in ("accuracy", "macro_f1", "f1_negativo", "train_minutes", "history")})


def cmd_build_index(_):
    from dxai.data import load_reviews_with_text
    from dxai.rag.index import ReviewIndex, SentenceTransformerEmbeddings

    index = ReviewIndex.build(load_reviews_with_text(), SentenceTransformerEmbeddings())
    index.save()
    print(f"indexed {index.size} reviews")


def cmd_eval_retrieval(args):
    from dxai.rag import evaluate
    from dxai.rag.index import ReviewIndex, SentenceTransformerEmbeddings

    _print(evaluate.run(ReviewIndex.load(), SentenceTransformerEmbeddings(), k=args.k)["summary"])


def cmd_ask(args):
    from dxai.rag.chain import ReviewQA, build_llm, llm_available
    from dxai.rag.index import ReviewIndex, SentenceTransformerEmbeddings
    from dxai.rag.retriever import ReviewRetriever

    retriever = ReviewRetriever(
        index=ReviewIndex.load(), embeddings=SentenceTransformerEmbeddings(), mode=args.mode
    )
    llm = build_llm() if llm_available() and not args.no_llm else None
    filters = {
        k: v
        for k, v in {"category": args.category, "customer_state": args.state, "late": args.late}.items()
        if v is not None
    }
    result = ReviewQA(retriever, llm).ask(args.question, filters=filters, k=args.k)
    _print(asdict(result))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dxai")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").set_defaults(func=cmd_prepare)
    sub.add_parser("train-risk").set_defaults(func=cmd_train_risk)

    p = sub.add_parser("train-baseline")
    p.add_argument("--train-size", type=int, default=None)
    p.set_defaults(func=cmd_train_baseline)

    p = sub.add_parser("finetune")
    p.add_argument("--train-size", type=int, default=12000)
    p.add_argument("--epochs", type=int, default=2)
    p.set_defaults(func=cmd_finetune)

    sub.add_parser("build-index").set_defaults(func=cmd_build_index)

    p = sub.add_parser("eval-retrieval")
    p.add_argument("--k", type=int, default=10)
    p.set_defaults(func=cmd_eval_retrieval)

    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p.add_argument("--k", type=int, default=settings.retrieval_k)
    p.add_argument("--category")
    p.add_argument("--state")
    p.add_argument("--late", type=int, choices=[0, 1])
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(func=cmd_ask)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
