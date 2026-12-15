import numpy as np
from pipeline.utils.docElement import DocElement
from numpy.typing import NDArray


def XYCut(
        e: list[DocElement],
        width: int,
        height: int,
        gap: int) -> list[DocElement]:
    """
        Function that sorts DocElements into reading order
    """
    def getGaps(proj: NDArray[np.bool], offset: int):
        """
            Find gap locations from vertical projection
        """
        if proj[0] == 0 or proj[-1] == 0:
            indices = np.where(proj == 1)[0]
            if proj[0] == 0:
                proj[:indices[0]+1] = 1
            if proj[-1] == 0:
                proj[indices[-1]-1:] = 1
        edges = np.diff(np.pad(proj, (1, 1), constant_values=(1, 1)))
        starts = np.where(edges == -1)[0]
        ends = np.where(edges == 1)[0]
        return [(start+offset, end+offset)
                for start, end in zip(starts, ends)
                if end-start >= gap]
    results = []

    def separateElements(
            elements: list[DocElement],
            gaps: list[int],
            vertical: bool,
            start: int,
            end: int) -> tuple[list[list[DocElement]], list[int], list[int]]:
        """
            Separate elements to sections divided by gaps
        """
        gaps.append(end)
        separated: list[list[DocElement]] = [[] for _ in range(len(gaps))]
        separatedStarts = []
        separatedEnds = []
        for element in elements:
            for i, middle in enumerate(gaps):
                if element.coords[2+vertical] < middle:
                    separated[i].append(element)
                    break
        prevStart = start
        for middle in gaps:
            separatedStarts.append(prevStart)
            separatedEnds.append(middle)
            prevStart = middle
        return separated, separatedStarts, separatedEnds

    def getBboxProjection(
            elements: list[DocElement],
            start: int,
            end: int,
            vertical: bool) -> NDArray[np.bool]:
        """
            Get binary vertical BBox projection
        """
        size = end - start
        proj = np.zeros(size, dtype=np.bool)
        for element in elements:
            relStart = element.coords[vertical] - start
            relEnd = element.coords[2+vertical] - start
            proj[relStart:relEnd] = 1
        return proj

    def r(
            elements: list[DocElement],
            x0: int,
            y0: int,
            x1: int,
            y1: int,
            vertical: bool,
            start=False) -> bool:
        """
            Recursive division of elements by found gaps
        """
        val1 = x0
        val2 = x1
        if vertical:
            val1 = y0
            val2 = y1
        w = x1 - x0
        h = y1 - y0
        if len(elements) == 1:
            results.extend(elements)
            return True
        if not elements or w < 30 or h < 30:
            return False
        proj = getBboxProjection(elements, val1, val2, vertical)
        gaps = getGaps(proj, val1)
        if gaps:
            mids = [(end+start)//2 for (start, end) in gaps]
            c = separateElements(elements, mids, vertical, val1, val2)
            separated, starts, ends = c
            for i, group in enumerate(separated):
                if vertical:
                    r(group, x0, starts[i], x1, ends[i], False)
                else:
                    r(group, starts[i], y0, ends[i], y1, True)
            return True
        else:
            if not start:
                # Jako reguła, lepiej sortować po Y niż po X
                elements.sort(key=lambda e: e.coords[1])
                results.extend(elements)
            return False
    if not r(e, 0, 0, width, height, False, True):
        r(e, 0, 0,  width, height, True)
    return results
