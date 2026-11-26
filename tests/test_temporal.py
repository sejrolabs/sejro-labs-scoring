import pandas as pd
import pytest

from mktscore.models.temporal import build_cohort, evaluate


def test_cohort_respects_scoring_and_label_boundaries() -> None:
    scoring = pd.Timestamp("2018-01-01")
    observed = scoring + pd.Timedelta(days=120)
    orders = pd.DataFrame(
        [
            ("a", "history", 0, 0, 10),
            ("a", "pending", -1, 1, 20),
            ("a", "last-day", 90, 120, 30),
            ("b", "history-b", -2, -1, None),
            ("b", "too-late-delivery", 90, 121, 40),
            ("b", "too-late-purchase", 91, 92, 50),
            ("c", "not-eligible", -1, 1, 60),
        ],
        columns=["customer_unique_id", "order_id", "purchase", "delivery", "montant"],
    )
    orders["order_purchase_timestamp"] = scoring + pd.to_timedelta(
        orders["purchase"], unit="D"
    )
    orders["order_delivered_customer_date"] = scoring + pd.to_timedelta(
        orders["delivery"], unit="D"
    )

    cohort = build_cohort(orders, scoring, observed)

    assert cohort["frequence"].to_dict() == {"a": 1, "b": 1}
    assert cohort["recence_jours"].to_dict() == {"a": 0, "b": 2}
    assert cohort.loc["a", "montant_articles_brl"] == 10
    assert cohort["montant_articles_brl"].isna().to_dict() == {"a": False, "b": True}
    assert cohort["rachat_90j"].to_dict() == {"a": 1, "b": 0}

    with pytest.raises(ValueError, match="Suivi incomplet"):
        build_cohort(orders, scoring, observed - pd.Timedelta(seconds=1))


def test_evaluation_rejects_unavailable_training_labels() -> None:
    scoring = pd.Timestamp("2018-01-01")
    with pytest.raises(ValueError, match="connues"):
        evaluate(
            pd.DataFrame(),
            [scoring],
            scoring + pd.Timedelta(days=119),
            scoring + pd.Timedelta(days=250),
        )
