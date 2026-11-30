from math import exp
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mktscore.api.app import app, create_app
from mktscore.models.artifact import load_artifact

RFM = {"recence_jours": 59, "frequence": 2, "montant_articles_brl": 99.80}
VERSION = "olist-logistic-v1"


def test_health_reports_loaded_model() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": VERSION}


def test_prediction_and_explanation_match_the_olist_reference() -> None:
    with TestClient(app) as client:
        prediction = client.post("/predict", json=RFM)
        explanation = client.post("/explain", json=RFM)

    assert prediction.status_code == explanation.status_code == 200
    predict_body = prediction.json()
    explain_body = explanation.json()
    assert predict_body["model_version"] == explain_body["model_version"] == VERSION
    probability = predict_body["probabilite_rachat_90j"]
    assert probability == pytest.approx(0.023816145332491573, abs=1e-12)
    assert explain_body["probabilite_rachat_90j"] == probability
    assert explain_body["unite"] == "log_odds"
    contributions = explain_body["contributions"]
    assert contributions == pytest.approx(
        {
            "recence_jours": 0.15158723736749763,
            "frequence": 0.9880085814210126,
            "montant_articles_brl": -0.006301693111321873,
        },
        abs=1e-12,
    )
    score = explain_body["reference_log_odds"] + sum(contributions.values())
    assert 1 / (1 + exp(-score)) == pytest.approx(probability, abs=1e-12)


@pytest.mark.parametrize("route", ["/predict", "/explain"])
def test_invalid_rfm_returns_422(route: str) -> None:
    with TestClient(app) as client:
        response = client.post(route, json={**RFM, "recence_jours": -1})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "recence_jours"]


def test_missing_amount_uses_exported_median() -> None:
    payload = {"recence_jours": 59, "frequence": 2}
    median = load_artifact().features["montant_articles_brl"].median
    with TestClient(app) as client:
        missing = client.post("/predict", json=payload)
        explicit = client.post(
            "/predict", json={**payload, "montant_articles_brl": median}
        )

    assert missing.status_code == explicit.status_code == 200
    assert missing.json() == explicit.json()


def test_service_rejects_incompatible_model_during_startup(tmp_path: Path) -> None:
    model = load_artifact()
    model.features.pop("frequence")
    path = tmp_path / "incompatible.json"
    path.write_text(model.model_dump_json(), encoding="utf-8")

    with pytest.raises(ValueError, match="contrat RFM"), TestClient(create_app(path)):
        pytest.fail("Un modèle incomplet a été chargé")


@pytest.mark.parametrize(
    ("body", "field"),
    [
        (
            '{"recence_jours":59,"frequence":2,"montant_articles_brl":1e999}',
            "montant_articles_brl",
        ),
        ('{"recence_jours":59,"frequence":9007199254740992}', "frequence"),
    ],
)
def test_nonrepresentable_numbers_return_422(body: str, field: str) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/explain", content=body, headers={"Content-Type": "application/json"}
        )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
