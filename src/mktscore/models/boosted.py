"""Modèle XGBoost pondéré avec sélection temporelle du nombre d’arbres."""

import pandas as pd
from xgboost import XGBClassifier


def fit_xgboost(
    early_train: pd.DataFrame,
    validation: pd.DataFrame,
    train: pd.DataFrame,
    features: list[str],
) -> XGBClassifier:
    early_target = early_train["rachat_90j"]
    validation_target = validation["rachat_90j"]
    target = train["rachat_90j"]
    if any(
        labels.nunique() != 2 for labels in (early_target, validation_target, target)
    ):
        raise ValueError("Chaque jeu XGBoost doit contenir les deux classes")

    params = {
        "max_depth": 3,
        "learning_rate": 0.05,
        "random_state": 42,
        "n_jobs": 2,
    }
    selection = XGBClassifier(
        **params,
        n_estimators=500,
        scale_pos_weight=(1 - early_target.mean()) / early_target.mean(),
        early_stopping_rounds=25,
        eval_metric="aucpr",
    )
    selection.fit(
        early_train[features],
        early_target,
        eval_set=[(validation[features], validation_target)],
        verbose=False,
    )
    rounds = selection.best_iteration + 1
    weight = (1 - target.mean()) / target.mean()
    print(f"XGBoost : {rounds} arbres | poids final des positifs={weight:.2f}")
    model = XGBClassifier(**params, n_estimators=rounds, scale_pos_weight=weight)
    model.fit(train[features], target)
    return model
