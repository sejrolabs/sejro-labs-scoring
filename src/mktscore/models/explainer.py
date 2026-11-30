"""Contributions SHAP interventionnelles de la logistique Olist."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]

from mktscore.models.calibrator import OBSERVED_THROUGH, TEST_DATE, TRAIN_DATES
from mktscore.models.temporal import (
    DELIVERY_BUFFER,
    FEATURES,
    HORIZON,
    build_cohort,
    load_delivered_orders,
    logistic_pipeline,
)

EXAMPLE_RANK = 500


def linear_shap(
    model: Pipeline, background: pd.DataFrame, clients: pd.DataFrame
) -> tuple[float, pd.DataFrame]:
    """Explique les log-odds après application du prétraitement ajusté."""
    transform = model[:-1]
    linear = model[-1]
    reference = transform.transform(background).mean(axis=0)
    base = float(linear.intercept_[0] + reference @ linear.coef_[0])
    values = (transform.transform(clients) - reference) * linear.coef_[0]
    return base, pd.DataFrame(values, index=clients.index, columns=clients.columns)


def fit_olist_reference(
    raw_dir: Path,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    if max(TRAIN_DATES) + HORIZON + DELIVERY_BUFFER > TEST_DATE:
        raise ValueError(
            "Les cibles d’entraînement doivent être disponibles au scoring"
        )

    orders = load_delivered_orders(raw_dir)
    train = pd.concat(
        [build_cohort(orders, date, OBSERVED_THROUGH) for date in TRAIN_DATES]
    )
    test = build_cohort(orders, TEST_DATE, OBSERVED_THROUGH)
    if train["rachat_90j"].nunique() != 2:
        raise ValueError("L’entraînement doit contenir les deux classes")

    model = logistic_pipeline()
    background = train[FEATURES]
    model.fit(background, train["rachat_90j"])
    return model, background, test[FEATURES]


def explain_olist(raw_dir: Path, output: Path) -> None:
    model, background, clients = fit_olist_reference(raw_dir)
    if len(clients) < EXAMPLE_RANK:
        raise ValueError("Il faut au moins 500 clients à expliquer")

    base, contributions = linear_shap(model, background, clients)
    reconstructed = base + contributions.sum(axis=1)
    logits = model.decision_function(clients)
    np.testing.assert_allclose(reconstructed, logits, rtol=0, atol=1e-10)

    probabilities = pd.Series(model.predict_proba(clients)[:, 1], index=clients.index)
    customer = probabilities.sort_values(ascending=False, kind="stable").index[
        EXAMPLE_RANK - 1
    ]
    feature_values = clients.loc[customer]
    example = {
        "rank": EXAMPLE_RANK,
        "probability": float(probabilities.loc[customer]),
        "log_odds": float(reconstructed.loc[customer]),
        "features": {
            name: None if pd.isna(value) else float(value)
            for name, value in feature_values.items()
        },
        "contributions": contributions.loc[customer].to_dict(),
    }
    report = {
        "training_dates": [date.date().isoformat() for date in TRAIN_DATES],
        "scoring_date": TEST_DATE.date().isoformat(),
        "explained_clients": len(clients),
        "unit": "log_odds",
        "background_rows": len(background),
        "base_log_odds": base,
        "max_absolute_additivity_error": float(np.max(np.abs(reconstructed - logits))),
        "global_mean_absolute_shap": contributions.abs().mean().to_dict(),
        "example": example,
    }
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{len(clients)} scores vérifiés | exemple au rang {EXAMPLE_RANK}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    explain_olist(args.raw_dir, args.output)


if __name__ == "__main__":
    main()
