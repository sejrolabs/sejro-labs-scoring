"""Mesure la latence HTTP d’un service Cloud Run authentifié."""

import argparse
import json
import math
import subprocess
from http.client import HTTPSConnection
from time import perf_counter
from urllib.parse import urlsplit

BODY = json.dumps({"recence_jours": 59, "frequence": 2, "montant_articles_brl": 99.8})
REFERENCE = 0.023816145332491573


def measure_service(url: str, requests: int) -> dict[str, float | int | str]:
    endpoint = urlsplit(url)
    host = endpoint.hostname
    if (
        endpoint.scheme != "https"
        or not host
        or not host.endswith(".run.app")
        or endpoint.path not in ("", "/")
        or endpoint.netloc != host
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("Fournir l’URL HTTPS run.app renvoyée par gcloud")
    if requests < 1:
        raise ValueError("Le nombre de requêtes doit être positif")

    token = subprocess.run(
        ["gcloud", "auth", "print-identity-token"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout.strip()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    connection = HTTPSConnection(host, timeout=30)

    def predict() -> tuple[float, str]:
        started = perf_counter()
        connection.request("POST", "/predict", body=BODY, headers=headers)
        response = connection.getresponse()
        data = response.read()
        elapsed_ms = (perf_counter() - started) * 1000
        if response.status != 200:
            raise RuntimeError(f"Cloud Run a répondu HTTP {response.status}")
        payload = json.loads(data)
        if not math.isclose(
            payload["probabilite_rachat_90j"], REFERENCE, rel_tol=0, abs_tol=1e-12
        ):
            raise RuntimeError("Probabilité différente du cas Olist de référence")
        version = payload["model_version"]
        if not isinstance(version, str) or not version:
            raise RuntimeError("Version de modèle invalide")
        return elapsed_ms, version

    try:
        first_ms, model_version = predict()
        subsequent = []
        for _ in range(requests):
            elapsed_ms, version = predict()
            if version != model_version:
                raise RuntimeError("Le modèle a changé pendant la mesure")
            subsequent.append(elapsed_ms)
    finally:
        connection.close()

    return {
        "model_version": model_version,
        "first_request_ms": first_ms,
        "subsequent_requests": requests,
        "subsequent_p95_ms": sorted(subsequent)[math.ceil(0.95 * requests) - 1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--requests", type=int, default=50)
    args = parser.parse_args()
    print(json.dumps(measure_service(args.url, args.requests), indent=2))


if __name__ == "__main__":
    main()
