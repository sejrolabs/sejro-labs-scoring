import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mktscore.monitoring.psi import population_stability
from mktscore.monitoring.run_audit import run_audit


def test_identical_distributions_with_different_sample_sizes() -> None:
    reference = np.array([0.0, 1.0, 2.0, np.nan])
    result = population_stability(reference, np.tile(reference, 3))

    assert result.psi == 0
    assert result.status == "stable"
    assert result.reference_proportions == result.observed_proportions


def test_detects_an_increase_in_recent_orders() -> None:
    reference = np.arange(100, dtype=float)
    observed = reference - 30
    result = population_stability(reference, observed)

    assert result.cutpoints == pytest.approx((np.arange(1, 10) * 9.9).tolist())
    assert result.status == "alerte"
    assert result.observed_proportions[0] == pytest.approx(0.30)


def test_constant_reference_detects_outliers_and_missing_values() -> None:
    result = population_stability(
        np.array([1.0, 1.0, 1.0]), np.array([0.0, 1.0, 2.0, np.nan])
    )

    assert np.isfinite(result.psi)
    assert result.status == "alerte"
    assert result.observed_proportions == [0.25, 0.25, 0.25, 0.25]


def test_all_missing_reference_keeps_a_missing_bucket() -> None:
    result = population_stability(np.array([np.nan]), np.array([np.nan, 2.0]))

    assert result.minimum is None
    assert result.observed_proportions == [0.5, 0.5]
    assert result.status == "alerte"


@pytest.mark.parametrize(
    "observed", [np.array([]), np.array([np.inf]), np.array([[1.0]])]
)
def test_invalid_observed_window(observed: np.ndarray) -> None:
    with pytest.raises(ValueError):
        population_stability(np.array([1.0]), observed)


def test_audit_writes_a_report_for_the_three_rfm_features(tmp_path: Path) -> None:
    reference = tmp_path / "reference.csv"
    observed = tmp_path / "observed.csv"
    output = tmp_path / "audit.json"
    baseline = pd.DataFrame(
        {
            "recence_jours": [1.0, 5.0, 10.0],
            "frequence": [1.0, 1.0, 2.0],
            "montant_articles_brl": [1.0, 5.0, 6.0],
        }
    )
    baseline.to_csv(reference, index=False)
    baseline.assign(frequence=20).to_csv(observed, index=False)

    run_audit(reference, observed, output)
    report = json.loads(output.read_text(encoding="utf-8"))

    assert report["observed"]["rows"] == 3
    assert report["features"]["frequence"]["status"] == "alerte"
    assert report["features"]["recence_jours"]["status"] == "stable"


def test_intermediate_shift_flags_surveillance() -> None:
    reference = np.repeat([0.0, 1.0], [50, 50])
    observed = np.repeat([0.0, 1.0], [34, 66])

    result = population_stability(reference, observed)

    assert 0.10 <= result.psi < 0.25
    assert result.status == "surveillance"
