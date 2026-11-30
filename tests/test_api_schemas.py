import math

import pytest
from pydantic import ValidationError

from mktscore.api.schemas import (
    ExplanationResponse,
    HealthResponse,
    PredictionResponse,
    ScoringRequest,
)
from mktscore.models.temporal import FEATURES

REFERENCE = {"recence_jours": 59, "frequence": 2, "montant_articles_brl": 99.80}
VERSION = "olist-logistic-v1"


def test_scoring_request_preserves_rfm_names_and_values() -> None:
    request = ScoringRequest.model_validate(REFERENCE)

    assert request.model_dump() == REFERENCE
    assert set(request.model_dump()) == set(FEATURES)


@pytest.mark.parametrize("amount", [{}, {"montant_articles_brl": None}])
def test_missing_amount_is_allowed(amount: dict[str, None]) -> None:
    request = ScoringRequest.model_validate(
        {"recence_jours": 0, "frequence": 1, **amount}
    )

    assert request.montant_articles_brl is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("recence_jours", -1),
        ("recence_jours", "59"),
        ("recence_jours", True),
        ("frequence", 0),
        ("frequence", 1.5),
        ("montant_articles_brl", -1),
        ("montant_articles_brl", math.nan),
        ("montant_articles_brl", math.inf),
        ("montant_articles_brl", True),
        ("customer_id", "non prévu"),
    ],
)
def test_scoring_request_rejects_invalid_data(field: str, value: object) -> None:
    with pytest.raises(ValidationError) as error:
        ScoringRequest.model_validate({**REFERENCE, field: value})

    assert error.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("probability", [0.0, 0.023816145332491573, 1.0])
def test_prediction_response_serializes_probability(probability: float) -> None:
    payload = {"model_version": VERSION, "probabilite_rachat_90j": probability}
    response = PredictionResponse.model_validate(payload)

    assert (
        PredictionResponse.model_validate_json(response.model_dump_json()) == response
    )
    assert response.model_dump() == payload


@pytest.mark.parametrize("probability", [-0.01, 1.01, math.nan, math.inf, "0.02"])
def test_prediction_response_rejects_invalid_probability(probability: object) -> None:
    with pytest.raises(ValidationError, match="probabilite_rachat_90j"):
        PredictionResponse.model_validate(
            {"model_version": VERSION, "probabilite_rachat_90j": probability}
        )


def test_health_response_requires_a_model_version() -> None:
    assert HealthResponse(status="ok", model_version=VERSION).model_dump() == {
        "status": "ok",
        "model_version": VERSION,
    }
    with pytest.raises(ValidationError, match="model_version"):
        HealthResponse(status="ok", model_version=" ")


def test_explanation_contract_uses_signed_finite_log_odds() -> None:
    payload = {
        "model_version": VERSION,
        "probabilite_rachat_90j": 0.023816145332491573,
        "unite": "log_odds",
        "reference_log_odds": -4.846581344034057,
        "contributions": {
            "recence_jours": 0.15158723736749763,
            "frequence": 0.9880085814210126,
            "montant_articles_brl": -0.006301693111321873,
        },
    }
    response = ExplanationResponse.model_validate(payload)
    assert response.model_dump() == payload
    assert set(response.contributions.model_dump()) == set(FEATURES)

    with pytest.raises(ValidationError, match="log_odds"):
        ExplanationResponse.model_validate({**payload, "unite": "pourcentage"})
    with pytest.raises(ValidationError, match="frequence"):
        ExplanationResponse.model_validate(
            {**payload, "contributions": {"recence_jours": 0.15, "frequence": math.inf}}
        )
