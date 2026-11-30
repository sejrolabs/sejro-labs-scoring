"""Enregistre le modèle JSON et le contrat de l’API dans MLflow local."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from urllib.request import urlopen

from mlflow import MlflowClient  # type: ignore[import-not-found]
from mlflow.entities.model_registry import ModelVersion  # type: ignore[import-not-found]
from mlflow.exceptions import MlflowException  # type: ignore[import-not-found]

TRACKING_URL = "http://mlflow:5000"
API_URL = "http://api:8080"
MODEL_NAME = "sejro-scoring-olist"
EXPERIMENT_NAME = "registre-scoring-local"
ARTIFACT_PATH = "scoring"


def read_api(path: str) -> dict[str, object]:
    with urlopen(f"{API_URL}/{path}", timeout=10) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise TypeError(f"Réponse JSON inattendue pour {path}")
    return cast(dict[str, object], payload)


def read_bundle(model_path: Path) -> tuple[str, dict[str, str]]:
    model_text = model_path.read_text(encoding="utf-8")
    alias = json.loads(model_text)["model_version"]
    if not isinstance(alias, str) or read_api("health").get("model_version") != alias:
        raise ValueError(
            "La version du fichier doit correspondre au modèle servi par l’API"
        )

    schema = read_api("openapi.json")
    paths = schema.get("paths")
    if not isinstance(paths, dict) or not {"/predict", "/explain"} <= paths.keys():
        raise ValueError("Le contrat OpenAPI doit décrire les routes de scoring")
    return alias, {
        "model.json": model_text,
        "openapi.json": json.dumps(schema, indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
    }


def create_version(
    client: MlflowClient, alias: str, bundle: dict[str, str], fingerprint: str
) -> ModelVersion:
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = (
        client.create_experiment(EXPERIMENT_NAME)
        if experiment is None
        else experiment.experiment_id
    )
    run = client.create_run(experiment_id, run_name=alias)
    run_id = run.info.run_id
    try:
        client.log_param(run_id, "model_version", alias)
        for name, contents in bundle.items():
            client.log_text(run_id, contents, f"{ARTIFACT_PATH}/{name}")
        version: ModelVersion = client.create_model_version(
            MODEL_NAME,
            source=f"runs:/{run_id}/{ARTIFACT_PATH}",
            run_id=run_id,
            tags={"bundle_sha256": fingerprint, "artifact_format": "mktscore-json"},
            await_creation_for=30,
        )
    except Exception:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id)
    return version


def register_model(model_path: Path) -> None:
    alias, bundle = read_bundle(model_path)
    fingerprint = hashlib.sha256(
        json.dumps(bundle, sort_keys=True).encode("utf-8")
    ).hexdigest()
    client = MlflowClient(tracking_uri=TRACKING_URL)
    try:
        model = client.get_registered_model(MODEL_NAME)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        model = client.create_registered_model(MODEL_NAME)

    current = model.aliases.get(alias)
    if current is None:
        version = next(
            (
                candidate
                for candidate in client.search_model_versions(f"name = '{MODEL_NAME}'")
                if candidate.tags.get("bundle_sha256") == fingerprint
                and candidate.status == "READY"
            ),
            None,
        )
        if version is None:
            version = create_version(client, alias, bundle, fingerprint)
    else:
        version = client.get_model_version(MODEL_NAME, current)
        if version.tags.get("bundle_sha256") != fingerprint:
            raise ValueError("Cet alias identifie déjà un autre modèle ou contrat")

    with TemporaryDirectory() as directory:
        for name, expected in bundle.items():
            downloaded = client.download_artifacts(
                version.run_id, f"{ARTIFACT_PATH}/{name}", directory
            )
            if Path(downloaded).read_text(encoding="utf-8") != expected:
                raise ValueError(f"Artefact différent après téléchargement : {name}")
    if current is None:
        client.set_registered_model_alias(MODEL_NAME, alias, version.version)
    print(
        f"{MODEL_NAME} · version {version.version} · alias {alias} · SHA-256 {fingerprint}"
    )


if __name__ == "__main__":
    register_model(Path("/project/model.json"))
