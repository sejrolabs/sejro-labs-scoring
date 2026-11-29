import numpy as np
import pandas as pd
import pytest

from mktscore.models.uplift import uplift_curve


def test_tied_scores_follow_random_targeting_regardless_of_row_order() -> None:
    data = pd.DataFrame(
        {"visit": [1, 0, 0, 0], "treatment": [1, 1, 0, 0], "score": [0, 0, 0, 0]}
    )
    curve = uplift_curve(data)

    pd.testing.assert_frame_equal(curve, uplift_curve(data.iloc[::-1]))
    np.testing.assert_allclose(curve["gain"], curve["share"] * 0.5)
    np.testing.assert_allclose(curve["qini"], curve["share"] * 0.25)


def test_prefix_without_controls_is_rejected() -> None:
    data = pd.DataFrame({"visit": [1, 0], "treatment": [1, 0], "score": [1, 0]})

    with pytest.raises(ValueError, match="deux groupes"):
        uplift_curve(data)
