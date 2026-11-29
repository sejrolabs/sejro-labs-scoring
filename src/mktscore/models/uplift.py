"""Benchmark des T-Learner et S-Learner sur Criteo Uplift v2.1."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]
from xgboost import XGBClassifier

FEATURES = [f"f{i}" for i in range(12)]
SEED = 42
BUDGET = 0.20


def load_sample(path: Path) -> pd.DataFrame:
    """Échantillonne environ 10 % des lignes sur toute l’archive."""
    rng = np.random.default_rng(SEED)
    columns = [*FEATURES, "visit", "treatment"]
    sample = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=200_000):
        sample.append(chunk.loc[rng.random(len(chunk)) < 0.10])
    return pd.concat(sample, ignore_index=True)


def uplift_curve(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Calcule les gains sur une grille de 1 %, en moyennant les ex æquo."""
    ranked = outcomes.assign(treated_visits=outcomes["visit"] * outcomes["treatment"])
    groups = ranked.groupby("score").agg(
        rows=("visit", "size"),
        treated=("treatment", "sum"),
        visits=("visit", "sum"),
        treated_visits=("treated_visits", "sum"),
    )
    cumulative = groups.sort_index(ascending=False).cumsum()
    share = np.linspace(0, 1, 101)
    prefix = share[1:] * len(outcomes)
    counts = {
        column: np.interp(
            prefix, np.r_[0, cumulative["rows"]], np.r_[0, cumulative[column]]
        )
        for column in ("treated", "visits", "treated_visits")
    }
    treated = counts["treated"]
    control = prefix - treated
    if (treated <= 0).any() or (control <= 0).any():
        raise ValueError("Chaque préfixe évalué doit contenir les deux groupes")
    treated_rate = counts["treated_visits"] / treated
    control_rate = (counts["visits"] - counts["treated_visits"]) / control
    lift = treated_rate - control_rate
    return pd.DataFrame(
        {
            "share": share,
            "lift": np.r_[0, lift],
            "gain": np.r_[0, share[1:] * lift],
            "qini": np.r_[0, treated / len(outcomes) * lift],
        }
    )


def run_benchmark(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample = load_sample(path)
    train, test = train_test_split(
        sample,
        test_size=0.30,
        random_state=SEED,
        stratify=sample[["treatment", "visit"]],
    )
    group_summary = (
        pd.concat({"train": train, "test": test}, names=["split"])
        .groupby(["split", "treatment"])["visit"]
        .agg(clients="size", visits="sum", visit_rate="mean")
    )

    def fit_model(rows: pd.DataFrame, features: list[str]) -> XGBClassifier:
        model = XGBClassifier(
            max_depth=4,
            n_estimators=100,
            learning_rate=0.1,
            random_state=SEED,
            n_jobs=4,
        )
        model.fit(rows[features], rows["visit"])
        return model

    treated = fit_model(train.loc[train["treatment"].eq(1)], FEATURES)
    control = fit_model(train.loc[train["treatment"].eq(0)], FEATURES)
    x_test = test[FEATURES]
    t_scores = treated.predict_proba(x_test)[:, 1] - control.predict_proba(x_test)[:, 1]

    s_model = fit_model(train, [*FEATURES, "treatment"])
    s_scores = (
        s_model.predict_proba(x_test.assign(treatment=1))[:, 1]
        - s_model.predict_proba(x_test.assign(treatment=0))[:, 1]
    )

    evaluation = test[["treatment", "visit"]]
    curves = {
        name: uplift_curve(evaluation.assign(score=scores))
        for name, scores in (
            ("T-Learner", t_scores),
            ("S-Learner", s_scores),
            ("Aléatoire", np.zeros(len(test))),
        )
    }
    metrics = []
    for name, curve in curves.items():
        share = curve["share"].to_numpy()
        qini = curve["qini"].to_numpy()
        budget_row = curve.iloc[round(BUDGET * 100)]
        metrics.append(
            {
                "modèle": name,
                "Qini": float(np.trapezoid(qini - share * qini[-1], share)),
                "AUUC": float(np.trapezoid(curve["gain"], share)),
                "visites / 1000 au top 20 %": float(budget_row["lift"]) * 1000,
            }
        )
    return (
        group_summary,
        pd.DataFrame(metrics).set_index("modèle"),
        pd.concat(curves, names=["modèle"]),
    )
