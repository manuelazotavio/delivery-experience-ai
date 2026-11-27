import re
import urllib.request

import numpy as np
import pandas as pd

from dxai.config import settings

RAW_FILES = [
    "olist_order_reviews_dataset",
    "olist_orders_dataset",
    "olist_order_items_dataset",
    "olist_products_dataset",
    "olist_sellers_dataset",
    "olist_customers_dataset",
    "product_category_name_translation",
]

SENTIMENT_LABELS = ["negativo", "neutro", "positivo"]


def download(force: bool = False) -> None:
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    for name in RAW_FILES:
        target = settings.raw_dir / f"{name}.csv"
        if target.exists() and not force:
            continue
        print(f"downloading {name}")
        urllib.request.urlretrieve(f"{settings.dataset_url}/{name}.csv", target)


def _read(name: str, dates: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(settings.raw_dir / f"{name}.csv", parse_dates=dates)


def clean_text(title: object, message: object) -> str:
    parts = [str(p).strip() for p in (title, message) if isinstance(p, str) and p.strip()]
    text = ". ".join(parts)
    text = re.sub(r"[\r\n\t]+", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def sentiment_from_score(score: int) -> str:
    if score <= 2:
        return "negativo"
    if score == 3:
        return "neutro"
    return "positivo"


def _latest_review_per_order(reviews: pd.DataFrame) -> pd.DataFrame:
    return (
        reviews.sort_values("review_answer_timestamp")
        .drop_duplicates("order_id", keep="last")
        .reset_index(drop=True)
    )


def _order_items(items: pd.DataFrame, products: pd.DataFrame, translation: pd.DataFrame) -> pd.DataFrame:
    products = products.merge(translation, on="product_category_name", how="left")
    items = items.merge(
        products[["product_id", "product_category_name_english", "product_weight_g"]],
        on="product_id",
        how="left",
    )
    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_products=("product_id", "nunique"),
        n_sellers=("seller_id", "nunique"),
        price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        weight_total_g=("product_weight_g", "sum"),
    )
    main = items.sort_values("price", ascending=False).drop_duplicates("order_id")
    main = main.set_index("order_id")[["seller_id", "product_category_name_english"]]
    main = main.rename(columns={"product_category_name_english": "category"})
    return agg.join(main).reset_index()


def _seller_history(frame: pd.DataFrame) -> pd.DataFrame:
    events = frame[["seller_id", "review_creation_date", "bad_review"]].dropna(subset=["seller_id"])
    events = events.sort_values("review_creation_date")
    grouped = events.groupby("seller_id")
    events["seller_prior_reviews"] = grouped.cumcount() + 1
    events["seller_prior_bad"] = grouped["bad_review"].cumsum()

    orders = frame[["order_id", "seller_id", "order_purchase_timestamp"]].dropna(subset=["seller_id"])
    merged = pd.merge_asof(
        orders.sort_values("order_purchase_timestamp"),
        events[["seller_id", "review_creation_date", "seller_prior_reviews", "seller_prior_bad"]],
        left_on="order_purchase_timestamp",
        right_on="review_creation_date",
        by="seller_id",
        allow_exact_matches=False,
    )
    merged[["seller_prior_reviews", "seller_prior_bad"]] = merged[
        ["seller_prior_reviews", "seller_prior_bad"]
    ].fillna(0)
    global_rate = frame["bad_review"].mean()
    prior_strength = 10
    merged["seller_prior_bad_rate"] = (merged["seller_prior_bad"] + prior_strength * global_rate) / (
        merged["seller_prior_reviews"] + prior_strength
    )
    return merged[["order_id", "seller_prior_reviews", "seller_prior_bad_rate"]]


def build_dataset() -> pd.DataFrame:
    order_dates = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    reviews = _latest_review_per_order(
        _read("olist_order_reviews_dataset", ["review_creation_date", "review_answer_timestamp"])
    )
    orders = _read("olist_orders_dataset", order_dates)
    customers = _read("olist_customers_dataset")
    sellers = _read("olist_sellers_dataset")
    items = _order_items(
        _read("olist_order_items_dataset"),
        _read("olist_products_dataset"),
        _read("product_category_name_translation"),
    )

    df = reviews.merge(orders, on="order_id", how="inner")
    df = df.merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")
    df = df.merge(items, on="order_id", how="left")
    df = df.merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left")

    day = pd.Timedelta(days=1)
    reference = df["order_delivered_customer_date"].fillna(df["review_creation_date"])
    df["delivered"] = df["order_delivered_customer_date"].notna().astype(int)
    df["delivery_gap_days"] = (reference - df["order_estimated_delivery_date"]) / day
    df["late"] = (df["delivery_gap_days"] > 0).astype(int)
    df["delivery_days"] = (reference - df["order_purchase_timestamp"]) / day
    df["promised_days"] = (df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]) / day
    df["approval_hours"] = (df["order_approved_at"] - df["order_purchase_timestamp"]) / pd.Timedelta(hours=1)
    df["carrier_days"] = (df["order_delivered_carrier_date"] - df["order_approved_at"]) / day
    df["freight_ratio"] = df["freight_total"] / df["price_total"].replace(0, np.nan)
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_dow"] = df["order_purchase_timestamp"].dt.dayofweek
    df["bad_review"] = (df["review_score"] <= 2).astype(int)
    df["text"] = [clean_text(t, m) for t, m in zip(df["review_comment_title"], df["review_comment_message"])]
    df["sentiment"] = df["review_score"].map(sentiment_from_score)

    df = df.merge(_seller_history(df), on="order_id", how="left")
    df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    df["split"] = time_split(df["order_purchase_timestamp"])
    return df


def time_split(timestamps: pd.Series, val_frac: float = 0.1, test_frac: float = 0.2) -> np.ndarray:
    ranks = timestamps.rank(method="first", pct=True).to_numpy()
    return np.where(ranks > 1 - test_frac, "test", np.where(ranks > 1 - test_frac - val_frac, "val", "train"))


def prepare() -> pd.DataFrame:
    download()
    df = build_dataset()
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(settings.processed_dir / "orders.parquet", index=False)
    return df


def load_orders() -> pd.DataFrame:
    return pd.read_parquet(settings.processed_dir / "orders.parquet")


def load_reviews_with_text() -> pd.DataFrame:
    df = load_orders()
    return df[df["text"].str.len() > 0].reset_index(drop=True)
