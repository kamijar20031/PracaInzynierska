import pytest
from dataclasses import dataclass
import numpy as np


@dataclass
class DocElementMock:
    coords: tuple[int, int, int, int]
    readOrder: int


@pytest.fixture
def docElementList():
    return [
        DocElementMock((0, 0, 10, 5), 0),
        DocElementMock((12, 0, 20, 12), 2),
        DocElementMock((0, 7, 10, 12), 1),
        DocElementMock((0, 15, 20, 25), 3)
    ]


@pytest.fixture()
def projection(request):
    size = request.param[0]
    coords = request.param[1:]
    proj = np.zeros(size, dtype=np.bool)
    for a, b in coords:
        proj[a:b] = 1
    return proj
