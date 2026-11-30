"""Exporte le modèle logistique brut retenu pour l’API CRM."""

import argparse
from pathlib import Path

import numpy as np

from mktscore.models.artifact import FeatureParameters, LogisticArtifact
from mktscore.models.calibrator import TRAIN_DATES
from mktscore.models.explainer import fit_olist_reference, linear_shap
from mktscore.models.temporal import FEATURES


def export_model(raw_dir: Path, output: Path) -> None:
    model, background, clients = fit_olist_reference(raw_dir)
    imputer, scaler, linear = (step for _, step in model.steps)
    reference = model[:-1].transform(background).mean(axis=0)
    reference_log_odds, expected_contributions = linear_shap(model, background, clients)
    artifact = LogisticArtifact(
        model_version="olist-logistic-v1",
        training_dates=[date.date().isoformat() for date in TRAIN_DATES],
        reference_log_odds=reference_log_odds,
        features={
            feature: FeatureParameters(
                median=float(imputer.statistics_[index]),
                mean=float(scaler.mean_[index]),
                scale=float(scaler.scale_[index]),
                coefficient=float(linear.coef_[0, index]),
                reference=float(reference[index]),
            )
            for index, feature in enumerate(FEATURES)
        },
    )
    serialized = artifact.model_dump_json(indent=2)
    reloaded = LogisticArtifact.model_validate_json(serialized)
    scores = []
    contributions = []
    for row in clients.itertuples(index=False, name=None):
        values = {
            feature: None if np.isnan(value) else value
            for feature, value in zip(FEATURES, row, strict=True)
        }
        score, explanation = reloaded.score(values)
        scores.append(score)
        contributions.append([explanation[feature] for feature in FEATURES])
    expected_scores = model.predict_proba(clients)[:, 1]
    np.testing.assert_allclose(scores, expected_scores, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        contributions,
        expected_contributions,
        rtol=0,
        atol=1e-12,
    )
    output.write_text(serialized + "\n", encoding="utf-8")
    print(f"{len(clients)} probabilités et explications vérifiées")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_model(args.raw_dir, args.output)


if __name__ == "__main__":
    main()
