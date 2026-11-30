"""Validation temporelle de la calibration isotonique sur Olist."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    average_precision_score,
    brier_score_loss,
)

from mktscore.models.temporal import (
    DELIVERY_BUFFER,
    FEATURES,
    HORIZON,
    build_cohort,
    load_delivered_orders,
    logistic_pipeline,
)

TRAIN_DATES = (pd.Timestamp("2017-08-01"), pd.Timestamp("2017-09-01"))
CALIBRATION_DATE = pd.Timestamp("2018-01-01")
TEST_DATE = pd.Timestamp("2018-05-01")
OBSERVED_THROUGH = pd.Timestamp("2018-09-01")


def evaluate_calibration(raw_dir: Path, reliability_csv: Path) -> None:
    if max(TRAIN_DATES) + HORIZON + DELIVERY_BUFFER > CALIBRATION_DATE:
        raise ValueError(
            "Les cibles d’entraînement doivent être disponibles en janvier"
        )
    if CALIBRATION_DATE + HORIZON + DELIVERY_BUFFER > TEST_DATE:
        raise ValueError("La cible de calibration doit être disponible en mai")

    orders = load_delivered_orders(raw_dir)
    train = pd.concat(
        [build_cohort(orders, date, OBSERVED_THROUGH) for date in TRAIN_DATES]
    )
    calibration = build_cohort(orders, CALIBRATION_DATE, OBSERVED_THROUGH)
    test = build_cohort(orders, TEST_DATE, OBSERVED_THROUGH)
    target = test["rachat_90j"]
    if any(
        cohort["rachat_90j"].nunique() != 2 for cohort in (train, calibration, test)
    ):
        raise ValueError("Chaque cohorte agrégée doit contenir les deux classes")

    model = logistic_pipeline()
    model.fit(train[FEATURES], train["rachat_90j"])
    calibration_scores = model.predict_proba(calibration[FEATURES])[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(calibration_scores, calibration["rachat_90j"])
    raw_scores = model.predict_proba(test[FEATURES])[:, 1]
    calibrated_scores = calibrator.predict(raw_scores)
    scores = test[["rachat_90j"]].assign(
        logistique=raw_scores,
        isotonique=calibrated_scores,
        taux_janvier=calibration["rachat_90j"].mean(),
    )
    for name in ("taux_janvier", "logistique", "isotonique"):
        print(
            f"{name} | Brier={brier_score_loss(target, scores[name]):.9f}"
            f" | AP={average_precision_score(target, scores[name]):.6f}"
            f" | rachats attendus={scores[name].sum():.2f}"
        )

    top = scores.sort_values("logistique", ascending=False, kind="stable").head(1000)
    print(
        f"Top 1000 brut | observés={top['rachat_90j'].sum()}"
        f" | attendus bruts={top['logistique'].sum():.2f}"
        f" | attendus calibrés={top['isotonique'].sum():.2f}"
    )
    print(f"Test | clients={len(test)} | rachats={target.sum()}")

    # Les deux courbes décrivent les mêmes segments CRM définis par le score brut.
    segments = pd.qcut(scores["logistique"], 10, duplicates="drop")
    reliability = scores.groupby(segments, observed=True).agg(
        clients=("rachat_90j", "size"),
        observed=("rachat_90j", "mean"),
        raw=("logistique", "mean"),
        isotonic=("isotonique", "mean"),
    )
    reliability.to_csv(reliability_csv, index=False, float_format="%.9f")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--reliability-csv", type=Path, required=True)
    args = parser.parse_args()
    evaluate_calibration(args.raw_dir, args.reliability_csv)


if __name__ == "__main__":
    main()
