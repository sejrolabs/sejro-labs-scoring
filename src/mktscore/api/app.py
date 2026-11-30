"""Service FastAPI de prédiction et d’explication du score CRM."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, cast

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mktscore.api.schemas import (
    ExplanationResponse,
    HealthResponse,
    PredictionResponse,
    ScoringRequest,
    ShapContributions,
)
from mktscore.models.artifact import LogisticArtifact, load_artifact


def get_model(request: Request) -> LogisticArtifact:
    return cast(LogisticArtifact, request.state.model)


LoadedModel = Annotated[LogisticArtifact, Depends(get_model)]


def create_app(artifact_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[dict[str, LogisticArtifact]]:
        model = load_artifact(artifact_path)
        if model.features.keys() != ScoringRequest.model_fields.keys():
            raise ValueError(
                "Les variables du modèle ne correspondent pas au contrat RFM"
            )
        yield {"model": model}

    app = FastAPI(title="Sejro Labs · Scoring CRM", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        _: Request, error: RequestValidationError
    ) -> JSONResponse:
        # Les entrées invalides peuvent contenir des valeurs non sérialisables en JSON.
        details = [
            {key: item[key] for key in ("loc", "msg", "type")}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.get("/health")
    def health(model: LoadedModel) -> HealthResponse:
        return HealthResponse(status="ok", model_version=model.model_version)

    @app.post("/predict")
    def predict(payload: ScoringRequest, model: LoadedModel) -> PredictionResponse:
        probability, _ = model.score(payload.model_dump())
        return PredictionResponse(
            model_version=model.model_version, probabilite_rachat_90j=probability
        )

    @app.post("/explain")
    def explain(payload: ScoringRequest, model: LoadedModel) -> ExplanationResponse:
        probability, contributions = model.score(payload.model_dump())
        return ExplanationResponse(
            model_version=model.model_version,
            probabilite_rachat_90j=probability,
            unite="log_odds",
            reference_log_odds=model.reference_log_odds,
            contributions=ShapContributions.model_validate(contributions),
        )

    return app


app = create_app()
