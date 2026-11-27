import pandas as pd

from dxai.data import _seller_history, clean_text, sentiment_from_score, time_split


def test_clean_text_joins_title_and_message():
    assert clean_text("Ótimo", "chegou\r\nrápido  demais") == "Ótimo. chegou rápido demais"
    assert clean_text(float("nan"), "  ok ") == "ok"
    assert clean_text(None, None) == ""


def test_sentiment_from_score():
    assert [sentiment_from_score(s) for s in (1, 2, 3, 4, 5)] == [
        "negativo",
        "negativo",
        "neutro",
        "positivo",
        "positivo",
    ]


def test_time_split_keeps_newest_orders_in_test():
    ts = pd.Series(pd.date_range("2018-01-01", periods=100, freq="D"))
    split = time_split(ts)
    assert (split[:70] == "train").all()
    assert (split[70:80] == "val").all()
    assert (split[80:] == "test").all()


def test_seller_history_only_uses_reviews_written_before_purchase():
    frame = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "seller_id": ["s1", "s1", "s1"],
            "order_purchase_timestamp": pd.to_datetime(["2018-01-01", "2018-01-05", "2018-01-20"]),
            "review_creation_date": pd.to_datetime(["2018-01-10", "2018-01-15", "2018-01-25"]),
            "bad_review": [1, 1, 0],
        }
    )
    history = _seller_history(frame).set_index("order_id")
    assert history.loc["o1", "seller_prior_reviews"] == 0
    assert history.loc["o2", "seller_prior_reviews"] == 0
    assert history.loc["o3", "seller_prior_reviews"] == 2
    assert history.loc["o3", "seller_prior_bad_rate"] > history.loc["o1", "seller_prior_bad_rate"]
