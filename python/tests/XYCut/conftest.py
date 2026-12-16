import pytest
from dataclasses import dataclass


@dataclass
class DocElementMock:
    coords: tuple[int, int, int, int]


@pytest.fixture
def DocElementList():
    return [
        DocElementMock((0, 0, 10, 5)),
        DocElementMock((12, 0, 20, 12)),
        DocElementMock((0, 7, 10, 12)),
        DocElementMock((0, 15, 20, 25))
    ]
