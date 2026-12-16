from pipeline.utils.XYCut import getGaps
import pytest
import numpy as np
from numpy.typing import NDArray


@pytest.mark.parametrize("projection, value", [
    ([26, (0, 10), (12, 15), (18, 22)], 2),
    ([50, (0, 10), (12, 15), (18, 22), (25, 50)], 3),
    ([50, (0, 51)], 0)
    ],
    indirect=["projection"])
def test_gapAmount(
        projection: NDArray[np.bool],
        value: int):
    """
        Test just the amount of gaps found
    """
    assert len(getGaps(projection, 0, 0)) == value


@pytest.mark.parametrize("projection, value", [
    ([26, (0, 10), (12, 15), (18, 22)], [(10, 12), (15, 18)]),
    ([50, (0, 10), (12, 15), (18, 22), (25, 50)], [
        (10, 12), (15, 18), (22, 25)]),
    ([50, (0, 51)], [])
    ],
    indirect=["projection"])
def test_gapPosition(
        projection: NDArray[np.bool],
        value: int):
    """
        Test actual gap positions
    """
    assert getGaps(projection, 0, 0) == value
