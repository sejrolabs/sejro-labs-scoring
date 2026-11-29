"""Recherche d’hyperparamètres XGBoost sur les cohortes temporelles Olist."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import optuna
import pandas as pd
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]
from xgboost import XGBClassifier

from mktscore.models.temporal import (
    DELIVERY_BUFFER,
    FEATURES,
    HORIZON,
    build_cohort,
    load_delivered_orders,
)

EARLY_DATES = ("2017-08-01", "2017-09-01")
VALIDATION_DATE = "2018-01-01"
TRAIN_DATES = ("2017-10-01", "2017-11-01", "2017-12-01", "2018-01-01")
TEST_DATE = "2018-05-01"
OBSERVED_THROUGH = "2018-09-01"
SEED = 42


def train_model(raw_dir: Path, output: Path, n_trials: int) -> None:
    if n_trials < 1:
        raise ValueError("Le nombre d’essais doit être positif")

    orders = load_delivered_orders(raw_dir)

    def cohort(date: str) -> pd.DataFrame:
        return build_cohort(orders, pd.Timestamp(date), pd.Timestamp(OBSERVED_THROUGH))

    def mature_training(dates: tuple[str, ...], cutoff: str) -> pd.DataFrame:
        if any(
            pd.Timestamp(date) + HORIZON + DELIVERY_BUFFER > pd.Timestamp(cutoff)
            for date in dates
        ):
            raise ValueError("Les cibles d’entraînement doivent être disponibles")
        return pd.concat([cohort(date) for date in dates])

    fit = mature_training(EARLY_DATES, VALIDATION_DATE)
    valid = cohort(VALIDATION_DATE)
    y_fit, y_valid = fit["rachat_90j"], valid["rachat_90j"]
    if y_fit.nunique() != 2 or y_valid.nunique() != 2:
        raise ValueError(
            "L’ajustement et la validation doivent contenir les deux classes"
        )

    imbalance = (len(y_fit) - y_fit.sum()) / y_fit.sum()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 1, 4),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
        }
        weight_power = trial.suggest_categorical("weight_power", [0.0, 0.5, 1.0])
        model = XGBClassifier(
            **params,
            n_estimators=500,
            early_stopping_rounds=25,
            eval_metric="aucpr",
            scale_pos_weight=imbalance**weight_power,
            random_state=SEED,
            n_jobs=2,
        )
        model.fit(
            fit[FEATURES], y_fit, eval_set=[(valid[FEATURES], y_valid)], verbose=False
        )
        trial.set_user_attr("n_estimators", model.best_iteration + 1)
        return float(
            average_precision_score(y_valid, model.predict_proba(valid[FEATURES])[:, 1])
        )

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.enqueue_trial(
        {
            "max_depth": 3,
            "learning_rate": 0.05,
            "min_child_weight": 1,
            "weight_power": 1.0,
        }
    )
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    params = best.params.copy()
    weight_power = params.pop("weight_power")
    train = mature_training(TRAIN_DATES, TEST_DATE)
    test = cohort(TEST_DATE)
    y_train, y_test = train["rachat_90j"], test["rachat_90j"]
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(
            "Le réentraînement et le test doivent contenir les deux classes"
        )

    model_params = {
        **params,
        "n_estimators": best.user_attrs["n_estimators"],
        "scale_pos_weight": ((len(y_train) - y_train.sum()) / y_train.sum())
        ** weight_power,
        "random_state": SEED,
        "n_jobs": 2,
    }
    model = XGBClassifier(**model_params)
    model.fit(train[FEATURES], y_train)
    scores = model.predict_proba(test[FEATURES])[:, 1]
    top = test.assign(score=scores).sort_values("score", ascending=False, kind="stable")
    hits = int(top.head(1000)["rachat_90j"].sum())
    report = {
        "versions": {
            name: version(name)
            for name in ("optuna", "xgboost", "pandas", "scikit-learn", "numpy")
        },
        "early_training_dates": EARLY_DATES,
        "validation_date": VALIDATION_DATE,
        "final_training_dates": TRAIN_DATES,
        "test_date": TEST_DATE,
        "observed_through": OBSERVED_THROUGH,
        "seed": SEED,
        "best_trial": best.number,
        "final_parameters": model_params,
        "test_average_precision": float(average_precision_score(y_test, scores)),
        "top_1000_hits": hits,
        "top_1000_recall": hits / int(y_test.sum()),
        "trials": [
            {
                "number": attempt.number,
                "state": attempt.state.name,
                "validation_average_precision": attempt.value,
                "parameters": attempt.params,
                "n_estimators": attempt.user_attrs.get("n_estimators"),
            }
            for attempt in study.trials
        ],
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Essai retenu : {best.number} | AP validation : {best.value}")
    print(f"AP test : {report['test_average_precision']:.6f} | top 1000 : {hits}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    train_model(args.raw_dir, args.output, args.trials)


if __name__ == "__main__":
    main()
