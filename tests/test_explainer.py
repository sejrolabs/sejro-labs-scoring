import numpy as np
import pandas as pd
import pytest

from mktscore.models.explainer import linear_shap
from mktscore.models.temporal import FEATURES, logistic_pipeline


def test_linear_shap_uses_the_transformed_reference() -> None:
    train = pd.DataFrame(
        [[60, 1, 20.0], [20, 1, 40.0], [4, 2, 90.0], [8, 3, 120.0]],
        columns=FEATURES,
    )
    model = logistic_pipeline().fit(train, [0, 0, 1, 1])
    background = train.iloc[:2]
    clients = pd.DataFrame([[4, 2, np.nan]], columns=FEATURES, index=["client"])

    base, contributions = linear_shap(model, background, clients)

    assert base == pytest.approx(model.decision_function(background).mean())
    assert contributions.index.tolist() == ["client"]
    assert contributions.columns.tolist() == FEATURES
    np.testing.assert_allclose(
        base + contributions.sum(axis=1), model.decision_function(clients)
    )
