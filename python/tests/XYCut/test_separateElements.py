from pipeline.utils.XYCut import separateElements


def test_separateElements(docElementList):
    """
        Test if elements are separated properly
    """
    separated, separatedStarts, separatedEnds = separateElements(
        docElementList, [14], True, 0, 26)
    numbers = [
        sorted([e.readOrder for e in sub])
        for sub in separated]
    assert numbers == [[0, 1, 2], [3]]


def test_separatedStarts(docElementList):
    """
        Test separatedStarts
    """
    separated, separatedStarts, separatedEnds = separateElements(
        docElementList, [14], True, 0, 26)
    assert separatedStarts == [0, 14]


def test_separatedEnds(docElementList):
    """
        Test separatedEnds
    """
    separated, separatedStarts, separatedEnds = separateElements(
        docElementList, [14], True, 0, 26)
    assert separatedEnds == [14, 26]
