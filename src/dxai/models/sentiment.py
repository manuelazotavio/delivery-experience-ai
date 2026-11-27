import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from dxai.config import settings
from dxai.data import SENTIMENT_LABELS

LABEL2ID = {label: i for i, label in enumerate(SENTIMENT_LABELS)}


def splits(
    df: pd.DataFrame, train_size: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["split"] == "train"]
    if train_size and train_size < len(train):
        train, _ = train_test_split(
            train, train_size=train_size, stratify=train["sentiment"], random_state=settings.seed
        )
    return train, df[df["split"] == "val"], df[df["split"] == "test"]


def evaluate(y_true: list[str], y_pred: list[str]) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "f1_negativo": round(f1_score(y_true, y_pred, labels=["negativo"], average="macro"), 4),
        "per_class": classification_report(
            y_true, y_pred, labels=SENTIMENT_LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=SENTIMENT_LABELS).tolist(),
    }


def tfidf_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"),
            ),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
        ]
    )
    model = LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced")
    return Pipeline([("features", features), ("model", model)])


def train_baseline(df: pd.DataFrame, train_size: int | None = None) -> dict:
    train, _, test = splits(df, train_size)
    started = time.perf_counter()
    pipe = tfidf_pipeline().fit(train["text"], train["sentiment"])
    result = evaluate(test["sentiment"].tolist(), pipe.predict(test["text"]).tolist())
    result.update(n_train=len(train), n_test=len(test), train_seconds=round(time.perf_counter() - started, 1))
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{train_size}" if train_size else ""
    joblib.dump(pipe, settings.artifacts_dir / f"sentiment_tfidf{suffix}.joblib")
    _write_report(f"sentiment_tfidf{suffix}", result)
    return result


class _Collator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[tuple[str, int]]) -> dict:
        texts, labels = zip(*batch)
        encoded = self.tokenizer(
            list(texts), truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"
        )
        encoded["labels"] = torch.tensor(labels)
        return encoded


def _class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=len(SENTIMENT_LABELS))
    weights = len(labels) / (len(SENTIMENT_LABELS) * counts)
    return torch.tensor(np.sqrt(weights), dtype=torch.float)


@torch.no_grad()
def _predict(model, tokenizer, texts: list[str], max_length: int, batch_size: int = 64) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start : start + batch_size],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        probs.append(torch.softmax(model(**encoded).logits, dim=-1).numpy())
    return np.concatenate(probs)


def finetune(
    df: pd.DataFrame,
    train_size: int = 12000,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 3e-5,
    max_length: int = 96,
) -> dict:
    torch.manual_seed(settings.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train, val, test = splits(df, train_size)
    val = val.sample(min(2000, len(val)), random_state=settings.seed)

    tokenizer = AutoTokenizer.from_pretrained(settings.transformer_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        settings.transformer_model,
        num_labels=len(SENTIMENT_LABELS),
        id2label=dict(enumerate(SENTIMENT_LABELS)),
        label2id=LABEL2ID,
    )

    y_train = train["sentiment"].map(LABEL2ID).to_numpy()
    loader = DataLoader(
        list(zip(train["text"].tolist(), y_train.tolist())),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_Collator(tokenizer, max_length),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=_class_weights(y_train))

    out_dir = settings.artifacts_dir / "sentiment_bertimbau"
    history, best_f1 = [], -1.0
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for step, batch in enumerate(loader, start=1):
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch + 1} step {step}/{len(loader)} loss {running / step:.4f}", flush=True)

        val_pred = _predict(model, tokenizer, val["text"].tolist(), max_length).argmax(1)
        val_f1 = f1_score(val["sentiment"].map(LABEL2ID), val_pred, average="macro")
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(running / len(loader), 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        print(history[-1], flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    best = AutoModelForSequenceClassification.from_pretrained(out_dir)
    test_pred = _predict(best, tokenizer, test["text"].tolist(), max_length).argmax(1)
    result = evaluate(test["sentiment"].tolist(), [SENTIMENT_LABELS[i] for i in test_pred])
    result.update(
        base_model=settings.transformer_model,
        n_train=len(train),
        n_test=len(test),
        epochs=epochs,
        max_length=max_length,
        history=history,
        train_minutes=round((time.perf_counter() - started) / 60, 1),
    )
    _write_report("sentiment_bertimbau", result)
    return result


class SentimentModel:
    def __init__(self, path=None, max_length: int = 96):
        path = path or settings.artifacts_dir / "sentiment_bertimbau"
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.max_length = max_length

    def predict(self, texts: list[str]) -> list[dict]:
        probs = _predict(self.model, self.tokenizer, texts, self.max_length)
        return [
            {
                "label": SENTIMENT_LABELS[int(p.argmax())],
                "scores": dict(zip(SENTIMENT_LABELS, p.round(4).tolist())),
            }
            for p in probs
        ]


def _write_report(name: str, payload: dict) -> None:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / f"{name}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
