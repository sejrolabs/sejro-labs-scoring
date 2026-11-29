"""Validation temporelle du score de rachat Olist."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline, make_pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from mktscore.data.loader import OlistDataLoader

HORIZON = pd.Timedelta(days=90)
DELIVERY_BUFFER = pd.Timedelta(days=30)
FEATURES = ["recence_jours", "frequence", "montant_articles_brl"]


def load_delivered_orders(raw_dir: Path) -> pd.DataFrame:
    loader = OlistDataLoader(raw_dir)
    orders = loader.load_orders()
    items = loader.load_order_items()
    loader.validate_order_links(orders, items)
    customers = pd.read_csv(raw_dir / "olist_customers_dataset.csv")[
        ["customer_id", "customer_unique_id"]
    ]
    prices = items.groupby("order_id")["price"]
    amounts = prices.sum().where(prices.count() == prices.size())
    return (
        orders.loc[orders["order_status"].eq("delivered")]
        .merge(customers, on="customer_id", how="left", validate="many_to_one")
        .dropna(subset=["order_delivered_customer_date", "customer_unique_id"])
        .join(amounts.rename("montant"), on="order_id")
    )


def build_cohort(
    orders: pd.DataFrame, scoring_date: pd.Timestamp, observed_through: pd.Timestamp
) -> pd.DataFrame:
    horizon_end = scoring_date + HORIZON
    label_available = horizon_end + DELIVERY_BUFFER
    if label_available > observed_through:
        raise ValueError(f"Suivi incomplet pour la cohorte du {scoring_date.date()}")

    purchase = orders["order_purchase_timestamp"]
    delivery = orders["order_delivered_customer_date"]
    history = orders.loc[purchase.le(scoring_date) & delivery.le(scoring_date)]
    by_customer = history.groupby("customer_unique_id")
    cohort = by_customer.agg(
        dernier_achat=("order_purchase_timestamp", "max"),
        frequence=("order_id", "size"),
    )
    cohort["recence_jours"] = (scoring_date - cohort["dernier_achat"]).dt.days
    amounts = by_customer["montant"]
    cohort["montant_articles_brl"] = amounts.sum().where(
        amounts.count() == cohort["frequence"]
    )
    repurchases = orders.loc[
        purchase.gt(scoring_date)
        & purchase.le(horizon_end)
        & delivery.le(label_available),
        "customer_unique_id",
    ]
    cohort["rachat_90j"] = cohort.index.isin(repurchases).astype(int)
    return cohort


def logistic_pipeline() -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def evaluate(
    orders: pd.DataFrame,
    train_dates: list[pd.Timestamp],
    test_date: pd.Timestamp,
    observed_through: pd.Timestamp,
    *,
    early_stopping_date: pd.Timestamp | None = None,
    early_training_dates: tuple[pd.Timestamp, ...] = (),
) -> None:
    if not train_dates or len(set(train_dates)) != len(train_dates):
        raise ValueError("Fournir des dates d’entraînement distinctes")
    if any(date + HORIZON + DELIVERY_BUFFER > test_date for date in train_dates):
        raise ValueError(
            "Les cibles d’entraînement doivent être connues à la date du test"
        )

    if early_stopping_date is not None:
        if early_stopping_date + HORIZON + DELIVERY_BUFFER > test_date:
            raise ValueError(
                "La cible de validation doit être connue à la date du test"
            )
        if not early_training_dates or len(set(early_training_dates)) != len(
            early_training_dates
        ):
            raise ValueError("Fournir des dates distinctes pour l’arrêt précoce")
        if any(
            date + HORIZON + DELIVERY_BUFFER > early_stopping_date
            for date in early_training_dates
        ):
            raise ValueError("Les cibles doivent être connues à la date de validation")

    train_cohorts = []
    for date in sorted(train_dates):
        cohort = build_cohort(orders, date, observed_through)
        train_cohorts.append(cohort)
        print(
            f"{date.date()} | clients={len(cohort)} | rachats={cohort['rachat_90j'].sum()}"
        )
    train = pd.concat(train_cohorts)
    test = build_cohort(orders, test_date, observed_through)
    print(
        f"{test_date.date()} | clients={len(test)} | rachats={test['rachat_90j'].sum()}"
    )
    if train["rachat_90j"].nunique() != 2 or test["rachat_90j"].nunique() != 2:
        raise ValueError("L’entraînement et le test doivent contenir les deux classes")

    model = logistic_pipeline()
    model.fit(train[FEATURES], train["rachat_90j"])
    scores = model.predict_proba(test[FEATURES])[:, 1]
    target = test["rachat_90j"]
    print(f"PR-AUC (average precision) : {average_precision_score(target, scores):.6f}")
    print(f"Référence sans classement : {target.mean():.6f}")

    ranked = test.assign(score=scores)
    rankings = [
        ("logistique", "score", False),
        ("récence", "recence_jours", True),
    ]
    if early_stopping_date is not None:
        from mktscore.models.boosted import fit_xgboost

        early_train = pd.concat(
            [
                build_cohort(orders, date, observed_through)
                for date in early_training_dates
            ]
        )
        validation = build_cohort(orders, early_stopping_date, observed_through)
        boosted = fit_xgboost(early_train, validation, train, FEATURES)
        boosted_scores = boosted.predict_proba(test[FEATURES])[:, 1]
        boosted_ap = average_precision_score(target, boosted_scores)
        print(f"PR-AUC XGBoost (average precision) : {boosted_ap:.6f}")
        ranked["score_xgboost"] = boosted_scores
        rankings.append(("XGBoost", "score_xgboost", False))

    budget = min(1000, len(test))
    for label, column, ascending in rankings:
        selected = ranked.sort_values(column, ascending=ascending, kind="stable")
        hits = selected.head(budget)["rachat_90j"].sum()
        print(
            f"Top {budget} {label} : {hits} rachats | rappel={hits / target.sum():.2%}"
        )
    print(f"Top {budget} aléatoire : {budget * target.mean():.2f} rachats attendus")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--observed-through", type=pd.Timestamp, required=True)
    parser.add_argument(
        "--train-dates",
        type=pd.Timestamp,
        nargs="+",
        default=[
            pd.Timestamp(date)
            for date in ("2017-10-01", "2017-11-01", "2017-12-01", "2018-01-01")
        ],
    )
    parser.add_argument(
        "--test-date", type=pd.Timestamp, default=pd.Timestamp("2018-05-01")
    )
    parser.add_argument("--early-stopping-date", type=pd.Timestamp)
    parser.add_argument("--early-training-dates", nargs="+", type=pd.Timestamp)
    args = parser.parse_args()
    if bool(args.early_stopping_date) != bool(args.early_training_dates):
        parser.error("Fournir les deux options d’arrêt précoce pour comparer XGBoost")
    evaluate(
        load_delivered_orders(args.raw_dir),
        args.train_dates,
        args.test_date,
        args.observed_through,
        early_stopping_date=args.early_stopping_date,
        early_training_dates=tuple(args.early_training_dates or ()),
    )


if __name__ == "__main__":
    main()
