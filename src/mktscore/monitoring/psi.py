"""Mesure de dérive des variables RFM par Population Stability Index."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class DriftResult:
    psi: float
    status: str
    minimum: float | None
    maximum: float | None
    cutpoints: list[float]
    reference_proportions: list[float]
    observed_proportions: list[float]


def population_stability(
    reference: Vector, observed: Vector, bins: int = 10, epsilon: float = 1e-6
) -> DriftResult:
    """Compare deux fenêtres avec des classes construites sur la référence."""
    if bins < 2 or not 0 < epsilon < 1:
        raise ValueError("Il faut au moins deux classes et un lissage entre 0 et 1")
    if any(values.ndim != 1 or not values.size for values in (reference, observed)):
        raise ValueError("Les deux fenêtres doivent être des vecteurs non vides")
    if np.isinf(reference).any() or np.isinf(observed).any():
        raise ValueError("Les valeurs doivent être finies ou manquantes")

    distinct = np.unique(reference[~np.isnan(reference)])
    minimum = float(distinct[0]) if distinct.size else None
    maximum = float(distinct[-1]) if distinct.size else None
    cuts = distinct[1:]
    if distinct.size > bins:
        quantiles = np.quantile(
            reference[~np.isnan(reference)], np.arange(1, bins) / bins
        )
        cuts = np.unique(
            quantiles[(quantiles > distinct[0]) & (quantiles < distinct[-1])]
        )

    def proportions(values: Vector) -> Vector:
        missing = np.isnan(values)
        if minimum is None or maximum is None:
            counts = np.array([np.count_nonzero(~missing), np.count_nonzero(missing)])
        else:
            # Sous la borne, classes internes, au-dessus, puis valeurs manquantes.
            indices = np.searchsorted(cuts, values, side="right") + 1
            indices[values < minimum] = 0
            indices[values > maximum] = len(cuts) + 2
            indices[missing] = len(cuts) + 3
            counts = np.bincount(indices, minlength=len(cuts) + 4)
        return counts / values.size

    expected = proportions(reference)
    actual = proportions(observed)
    expected_smooth = (expected + epsilon) / (1 + len(expected) * epsilon)
    actual_smooth = (actual + epsilon) / (1 + len(actual) * epsilon)
    psi = float(
        np.sum(
            (actual_smooth - expected_smooth) * np.log(actual_smooth / expected_smooth)
        )
    )
    status = "stable"
    if psi >= 0.25:
        status = "alerte"
    elif psi >= 0.10:
        status = "surveillance"
    return DriftResult(
        psi, status, minimum, maximum, cuts.tolist(), expected.tolist(), actual.tolist()
    )
