"""Paramètres d’inférence de la logistique exportés en JSON."""

from collections.abc import Mapping
from importlib.resources import files
from math import exp
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class FeatureParameters(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    median: float
    mean: float
    scale: float = Field(gt=0)
    coefficient: float
    reference: float

    def contribution(self, value: float | None) -> float:
        imputed = self.median if value is None else value
        standardized = (imputed - self.mean) / self.scale
        return (standardized - self.reference) * self.coefficient


class LogisticArtifact(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    model_version: str = Field(min_length=1, pattern=r"\S")
    training_dates: list[str]
    reference_log_odds: float
    features: dict[str, FeatureParameters]

    def score(
        self, values: Mapping[str, int | float | None]
    ) -> tuple[float, dict[str, float]]:
        contributions = {
            name: params.contribution(values[name])
            for name, params in self.features.items()
        }
        log_odds = self.reference_log_odds + sum(contributions.values())
        if log_odds >= 0:
            probability = 1 / (1 + exp(-log_odds))
        else:
            odds = exp(log_odds)
            probability = odds / (1 + odds)
        return probability, contributions


def load_artifact(path: Path | None = None) -> LogisticArtifact:
    artifact = (
        files("mktscore.models").joinpath("olist_logistic_v1.json")
        if path is None
        else path
    )
    return LogisticArtifact.model_validate_json(artifact.read_text(encoding="utf-8"))
