"""Contrats JSON du service de scoring CRM."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_JSON_INTEGER = 2**53 - 1
ModelVersion = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _ApiModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class ScoringRequest(_ApiModel):
    recence_jours: int = Field(
        ge=0, le=MAX_JSON_INTEGER, description="Jours depuis le dernier achat livré."
    )
    frequence: int = Field(
        ge=1, le=MAX_JSON_INTEGER, description="Nombre de commandes déjà livrées."
    )
    montant_articles_brl: float | None = Field(
        default=None,
        ge=0,
        description="Montant cumulé des articles hors livraison, en BRL.",
    )


class HealthResponse(_ApiModel):
    status: Literal["ok"]
    model_version: ModelVersion


class PredictionResponse(_ApiModel):
    model_version: ModelVersion
    probabilite_rachat_90j: float = Field(
        ge=0, le=1, description="Probabilité brute de rachat à 90 jours."
    )


class ShapContributions(_ApiModel):
    recence_jours: float
    frequence: float
    montant_articles_brl: float


class ExplanationResponse(PredictionResponse):
    unite: Literal["log_odds"]
    reference_log_odds: float
    contributions: ShapContributions
