from pipeline.utils.XYCut import XYCut


def test_XYCutOrder(
        docElementList):
    """
        Test the order of elements in the function
    """
    elements = XYCut(docElementList, 21, 26, 0)
    order = [element.readOrder for element in elements]
    assert all(order[i] <= order[i + 1] for i in range(len(order) - 1))


def test_XYCutNumber(
        docElementList):
    """
        Test whether the function doesn't lose elements
    """
    assert len(XYCut(docElementList, 21, 26, 0)) == 4
