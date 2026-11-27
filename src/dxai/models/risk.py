import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from dxai.config import settings

NUMERIC = [
    "delivered",
    "delivery_gap_days",
    "late",
    "delivery_days",
    "promised_days",
    "approval_hours",
    "carrier_days",
    "n_items",
    "n_products",
    "n_sellers",
    "price_total",
    "freight_total",
    "freight_ratio",
    "weight_total_g",
    "same_state",
    "purchase_month",
    "purchase_dow",
    "seller_prior_reviews",
    "seller_prior_bad_rate",
]
CATEGORICAL = ["category", "customer_state", "seller_state"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "bad_review"


def _gbm() -> Pipeline:
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    pre = ColumnTransformer(
        [("cat", encoder, CATEGORICAL)], remainder="passthrough", verbose_feature_names_out=False
    )
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=600,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=list(range(len(CATEGORICAL))),
        early_stopping=True,
        validation_fraction=0.1,
        random_state=settings.seed,
    )
    return Pipeline([("pre", pre), ("model", model)])


def _logistic() -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore", min_frequency=50)
    pre = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    return Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=2000, C=0.5))])


def _scores(y: np.ndarray, p: np.ndarray, base_rate: float, probabilistic: bool = True) -> dict:
    order = np.argsort(-p, kind="stable")
    top = order[: max(1, int(0.1 * len(p)))]
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4) if probabilistic else None,
        "precision_at_top10pct": round(float(y[top].mean()), 4),
        "lift_at_top10pct": round(float(y[top].mean() / base_rate), 2),
        "recall_at_top10pct": round(float(y[top].sum() / y.sum()), 4),
    }


def train(df: pd.DataFrame) -> dict:
    train_df = df[df["split"] != "test"]
    test_df = df[df["split"] == "test"]
    x_train, y_train = train_df[FEATURES], train_df[TARGET].to_numpy()
    x_test, y_test = test_df[FEATURES], test_df[TARGET].to_numpy()
    base_rate = float(y_test.mean())

    results = {"base_rate_test": round(base_rate, 4), "n_train": len(train_df), "n_test": len(test_df)}
    gap_rank = x_test["delivery_gap_days"].fillna(0).rank(pct=True).to_numpy()
    results["rule_delivery_gap_only"] = _scores(y_test, gap_rank, base_rate, probabilistic=False)

    logistic = _logistic().fit(x_train, y_train)
    results["logistic_regression"] = _scores(y_test, logistic.predict_proba(x_test)[:, 1], base_rate)

    gbm = _gbm().fit(x_train, y_train)
    p_test = gbm.predict_proba(x_test)[:, 1]
    results["gradient_boosting"] = _scores(y_test, p_test, base_rate)

    sample = test_df.sample(min(5000, len(test_df)), random_state=settings.seed)
    importance = permutation_importance(
        gbm,
        sample[FEATURES],
        sample[TARGET],
        scoring="roc_auc",
        n_repeats=5,
        random_state=settings.seed,
        n_jobs=-1,
    )
    ranked = sorted(zip(FEATURES, importance.importances_mean), key=lambda kv: -kv[1])
    results["permutation_importance_auc_drop"] = {k: round(float(v), 4) for k, v in ranked[:10]}

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(gbm, settings.artifacts_dir / "risk_model.joblib")
    _write_report("risk_model", results)
    return results


def load():
    return joblib.load(settings.artifacts_dir / "risk_model.joblib")


def predict(model, orders: pd.DataFrame) -> np.ndarray:
    frame = orders.reindex(columns=FEATURES)
    return model.predict_proba(frame)[:, 1]


def _write_report(name: str, payload: dict) -> None:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / f"{name}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
