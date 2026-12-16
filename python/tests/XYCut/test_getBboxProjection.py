from pipeline.utils.XYCut import getBboxProjection
import pytest
import numpy as np


@pytest.mark.parametrize("start, end, vertical, count", [
    (0, 21, False, 21), (0, 26, True, 24),
    (0, 14, True, 13)])
def test_projectionCount(
        docElementList,
        start: int,
        end: int,
        vertical: bool,
        count: int):
    """
        Test just the amount of projection found
    """
    assert np.sum(getBboxProjection(
        docElementList, start, end, vertical)) == count
