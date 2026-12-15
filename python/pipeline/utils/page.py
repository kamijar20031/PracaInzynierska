from PIL import Image, ImageOps
from scipy import ndimage
from zdania.model.modelManager import OCRModelManager
import cv2
from segmenty.UNet.inferenceUtils.others import resizePred
from segmenty.UNet.inferenceUtils.postprocessing import extractElements
from numpy.typing import NDArray
import numpy as np
from typing import Any


def detectTextLines(crop: Image.Image) -> list[tuple[int, int, int, int]]:
    """
        Function that detects lines in a single crop
        and returns their bounding boxes.
    """
    gray: NDArray[np.uint8] = np.array(crop.convert("L"))
    binary: NDArray[np.bool] = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 23, 15).astype(bool)
    # img = Image.fromarray(binary)
    # ran = random.random()
    # img.save(f"temp/{ran}-basic.png")
    binary = ndimage.binary_dilation(
        binary,
        structure=np.ones((1, 5), dtype=bool),
        iterations=2)
    binary = ndimage.binary_erosion(
        binary,
        structure=np.ones((3, 1), dtype=bool),
        iterations=3)
    binary = ndimage.binary_dilation(
        binary,
        structure=np.ones((1, 9), dtype=bool),
        iterations=7)
    binary = ndimage.binary_opening(
        binary,
        structure=np.ones((2, 15), dtype=bool))
    blurred: NDArray[np.float32] = ndimage.gaussian_filter(
        binary.astype(float),
        sigma=2)
    binaryFromBlur: NDArray[np.bool] = blurred > 0.4
    labels, num_lines = ndimage.label(binaryFromBlur)
    dilated_labels: NDArray[np.int32] = labels.copy()

    for i in range(1, num_lines + 1):
        line: NDArray[np.bool] = labels == i
        pixels = np.count_nonzero(line)
        if pixels < 500:
            continue
        dilated: NDArray[np.bool] = ndimage.binary_dilation(
                line, structure=np.ones((3, 3), dtype=bool),
                iterations=3
            )
        # MUSI BYC DILATED_LABELS==0, BO INACZEJ NADPISZE INNE
        dilated_labels[dilated & (dilated_labels == 0)] = i
    objects = ndimage.find_objects(dilated_labels)
    lines = [(coords[1].start,
              coords[0].start,
              coords[1].stop,
              coords[0].stop)
             for coords in objects
             if coords is not None]
    return lines


def sortTextLines(
                  lines: list[tuple[int, int, int, int]]
                 ) -> list[tuple[int, int, int, int]]:
    """
        Sort text lines by their reading order
    """
    i = 0
    groups = []
    while i < len(lines):
        start = lines[i]
        group = [start]
        for box in lines[i+1:]:
            coverage = lineOverlap(start, box)
            if coverage >= 0.4:
                group.append(box)
                lines.remove(box)
        group.sort(key=lambda box: box[0])
        groups.append(group)
        i += 1
    groups.sort(key=lambda group: group[0][1])
    newLines = []
    for group in groups:
        newLines.extend(group)
    return newLines


def lineOverlap(
                a: tuple[int, int, int, int], b: tuple[int, int, int, int]
               ) -> float:
    """
        Check vertical coverage of two bounding boxes
    """
    inters = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    h = min(a[3] - a[1], b[3] - b[1])
    return inters/h


class Page:
    """
        Class that represents a single pdf page
    """
    def __init__(self, img: Image.Image, predictions: NDArray[np.uint8]):
        self.pred: NDArray[np.uint8] = predictions
        self.image = img
        self.texts: list[dict[str, Any]] = []
        self.titles: list[dict[str, Any]] = []
        self.images: list[tuple[int, int, int, int]] = []
        self.formulas: list[tuple[int, int, int, int]] = []

    def mapYProfile(self) -> NDArray[np.bool]:
        """
            Map a binary vertical profile of page
        """
        yProfile = np.zeros(self.image.size[1], dtype=np.int8)
        for image in self.images:
            x, y, x1, y1 = image
            yProfile[y:y1] = 1
        for formula in self.formulas:
            x, y, x1, y1 = formula
            yProfile[y:y1] = 1
        for text in self.texts:
            x, y, x1, y1 = text["coords"]
            yProfile[y:y1] = 1
        for text in self.titles:
            x, y, x1, y1 = text["coords"]
            yProfile[y:y1] = 1
        normalized = (
                      np.interp(
                        np.linspace(0, self.image.size[1] - 1, 1000),
                        np.arange(self.image.size[1]),
                        yProfile) >= 0.5
                     ).astype(np.bool)
        return normalized

    def extractElements(self):
        """
            Extract elements from the prediction array
        """
        packed = extractElements(self.pred, self.image.size)
        texts, titles, formulas, images = packed
        self.images = images
        self.texts = texts
        self.titles = titles
        self.formulas = formulas

    def predictTextLines(self) -> None:
        """
            Predict text lines from titles and texts,
            using the OCRManager
        """
        texts = [*self.texts, *self.titles]
        linesSizes: list[int] = []
        linesToProcess: list[Image.Image] = []
        textLines: list[str] = []
        for segment in texts:
            cropped = self.image.crop(segment["coords"])
            lines = detectTextLines(cropped)
            lines = sortTextLines(lines)
            count = 0
            for (lx1, ly1, lx2, ly2) in lines:
                height = ly2 - ly1
                width = lx2 - lx1
                if height > 8 and width > 5 and height * width > 1000:
                    line = cropped.crop((lx1, ly1, lx2, ly2))
                    line = ImageOps.expand(
                                           line,
                                           border=int(height/4),
                                           fill="white")
                    linesToProcess.append(line)
                    count += 1
            linesSizes.append(count)
        textBatchSize = 16
        for i in range(0, len(linesToProcess), textBatchSize):
            batched = linesToProcess[i:i+textBatchSize]
            textsTemp = OCRModelManager.getTextFromImages(batched)
            textLines.extend(textsTemp)
            # print(f"{text}")
            # line.save(f"temp/segment-{j}-text-{i}.png")
        count = 0
        for segment, numLines in zip(texts, linesSizes):
            segment["text"] = textLines[count:numLines+count]
            count += numLines

    def processImage(self):
        """
            Method that processes the page image
        """
        self.pred = resizePred(self.image.size, self.pred)
        self.extractElements()
        self.predictTextLines()
