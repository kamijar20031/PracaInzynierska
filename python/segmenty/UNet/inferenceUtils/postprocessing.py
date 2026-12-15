from scipy import ndimage
from segmenty.UNet.inferenceUtils.masks import DocType
import numpy as np
from utils.bboxes import bboxCoverage
from typing import Any
from numpy.typing import NDArray


def getCoordsFromBBoxSet(
                         boxsets: list[set[tuple[int, int, int, int]]]
                        ) -> list[tuple[int, int, int, int]]:
    """
        Breakup of group sets into bboxes that fit all group members
    """
    bboxes = []
    for boxset in boxsets:
        x0 = min(boxset, key=lambda box: box[0])[0]
        y0 = min(boxset, key=lambda box: box[1])[1]
        x1 = max(boxset, key=lambda box: box[2])[2]
        y1 = max(boxset, key=lambda box: box[3])[3]
        bboxes.append((x0, y0, x1, y1))
    return bboxes


def morphBboxes(
                boxes: list[tuple[int, int, int, int]]
               ) -> list[set[tuple[int, int, int, int]]]:
    """
        Merging of different bboxes into groups,
        based on their area coverage
    """
    groups: list[set[tuple[int, int, int, int]]] = []
    for box in boxes:
        matching = []
        for group in groups:
            if any(
                   bboxCoverage(box, other) >= 0.2
                   or bboxCoverage(other, box) >= 0.2
                   for other in group):
                matching.append(group)
        if not matching:
            groups.append({box})
        else:
            merged = {box}
            for group in matching:
                merged.update(group)
                groups.remove(group)
            groups.append(merged)

    return groups


def extractElements(pred: NDArray[np.uint8],
                    res: tuple[int, int]
                    ) -> tuple[
                               list[Any],
                               list[Any],
                               list[Any],
                               list[Any]]:
    """
        Extracting elements from the prediction array
    """
    texts: list[dict[str, Any]] = []
    titles: list[dict[str, Any]] = []
    images: list[tuple[int, int, int, int]] = []
    formulas: list[tuple[int, int, int, int]] = []
    w, h = res
    elements = (pred != DocType.BACKGROUND.value)
    label, features = ndimage.label(elements,
                                    structure=np.ones((3, 3),
                                                      dtype=bool))
    objectsFound = ndimage.find_objects(label)
    objects = [
               (coords[1].start,
                coords[0].start,
                coords[1].stop,
                coords[0].stop)
               for coords in objectsFound
               if coords is not None
              ]
    objects = getCoordsFromBBoxSet(morphBboxes(objects))
    for region in objects:
        if region is None:
            continue
        x1, y1, x2, y2 = region
        w1 = x2 - x1
        h1 = y2 - y1
        if w1 * h1 < 600 or h1 < 5 or w1 < 5:
            continue
        cnt = np.count_nonzero(pred[y1:y2, x1:x2])
        formulaCnt = np.count_nonzero(pred[y1:y2, x1:x2] == 2)
        titleCnt = np.count_nonzero(pred[y1:y2, x1:x2] == 4)
        imageCnt = np.count_nonzero(pred[y1:y2, x1:x2] == 3)
        data = (x1, y1, x2, y2)
        if imageCnt / cnt > 0.3:
            images.append(data)
        elif formulaCnt / cnt > 0.3:
            formulas.append(data)
        elif titleCnt / cnt > 0.65:
            titles.append({"coords": data, "prob": titleCnt/cnt})
        else:
            texts.append({"coords": data})
    return texts, titles, formulas, images
