"""Vérifie l’API de scoring locale et mesure la latence des appels chauds."""

import argparse
import json
from http.client import HTTPConnection
from math import ceil, exp, isclose
from time import perf_counter
from typing import Any

REFERENCE_RFM = {"recence_jours": 59, "frequence": 2, "montant_articles_brl": 99.8}
REFERENCE_PROBABILITY = 0.023816145332491573
MODEL_VERSION = "olist-logistic-v1"


def verify_api(port: int, n_requests: int) -> dict[str, int | float | str]:
    if not 1 <= port <= 65535 or n_requests < 1:
        raise ValueError("Le port doit être valide et le nombre de requêtes positif")
    connection = HTTPConnection("127.0.0.1", port, timeout=5)

    def call(
        route: str, payload: dict[str, int | float] | None = None, expected: int = 200
    ) -> tuple[dict[str, Any], float]:
        started = perf_counter()
        if payload is None:
            connection.request("GET", route)
        else:
            connection.request(
                "POST", route, json.dumps(payload), {"Content-Type": "application/json"}
            )
        response = connection.getresponse()
        data = response.read()
        elapsed_ms = (perf_counter() - started) * 1000
        if response.status != expected:
            raise RuntimeError(
                f"{route} a renvoyé HTTP {response.status}, attendu {expected}"
            )
        decoded: dict[str, Any] = json.loads(data)
        return decoded, elapsed_ms

    try:
        health, _ = call("/health")
        if health != {"status": "ok", "model_version": MODEL_VERSION}:
            raise RuntimeError("État ou version du modèle inattendu")
        prediction, _ = call("/predict", REFERENCE_RFM)
        probability = float(prediction["probabilite_rachat_90j"])
        if prediction["model_version"] != MODEL_VERSION or not isclose(
            probability, REFERENCE_PROBABILITY, rel_tol=0, abs_tol=1e-12
        ):
            raise RuntimeError("Probabilité différente du cas Olist de référence")
        explanation, _ = call("/explain", REFERENCE_RFM)
        log_odds = explanation["reference_log_odds"] + sum(
            explanation["contributions"].values()
        )
        if (
            explanation["model_version"] != MODEL_VERSION
            or explanation["unite"] != "log_odds"
            or explanation["probabilite_rachat_90j"] != probability
            or not isclose(
                1 / (1 + exp(-log_odds)), probability, rel_tol=0, abs_tol=1e-12
            )
        ):
            raise RuntimeError("Explication SHAP incohérente avec le score")
        call("/predict", {**REFERENCE_RFM, "recence_jours": -1}, expected=422)

        timings = []
        for _ in range(n_requests):
            current, latency = call("/predict", REFERENCE_RFM)
            if current != prediction:
                raise RuntimeError("Le score ou le modèle a changé pendant la mesure")
            timings.append(latency)
    finally:
        connection.close()

    return {
        "model_version": MODEL_VERSION,
        "reference_probability": probability,
        "invalid_request_status": 422,
        "warm_requests": n_requests,
        "warm_p95_ms": round(sorted(timings)[ceil(0.95 * n_requests) - 1], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--requests", type=int, default=50)
    args = parser.parse_args()
    print(json.dumps(verify_api(args.port, args.requests), indent=2))


if __name__ == "__main__":
    main()
