import numpy as np
from segmenty.UNet.model.modelManager import UNetModelManager
from collections import defaultdict
from utils.consts import DocType
from numpy.typing import NDArray
from PIL import Image


class Masks:
    """
        Class used for managing the object masks
    """
    def __init__(self) -> None:
        self.masks: dict[int, list[NDArray[np.bool]]] = defaultdict(list)

    def passPred(self, pred, predLogits) -> None:
        """
            Pass predictions into the class object
        """
        self.predTop = pred
        self.predLogits = predLogits

    def addMaskF(self,
                 fromMask: DocType,
                 toMask: DocType,
                 threshold: float
                 ) -> None:
        """
            Legacy function for applying mask modificaition.
            Might be helpful later
        """
        temp = (
                (self.predTop[0] == fromMask.value)
                & (self.predTop[1] == toMask.value)
                & ((self.predLogits[0] - self.predLogits[1]) < threshold)
               )
        self.masks[toMask.value].append(temp)

    def addMaskS(
                 self,
                 fromMask1: DocType,
                 fromMask2: DocType,
                 toMask: DocType,
                 threshold: float
                ) -> None:
        """
            Legacy function for applying mask modificaition.
            Might be helpful later
        """
        temp = (
                (self.predTop[0] == fromMask1.value)
                & (self.predTop[1] == fromMask2.value)
                & (self.predTop[2] == toMask.value)
                & ((self.predLogits[0] - self.predLogits[2]) < threshold)
               )
        self.masks[toMask.value].append(temp)

    def getMask(self, target: int) -> NDArray[np.bool]:
        """
            Merge all modification logic
        """
        mask = np.zeros(self.predTop.shape[1:], dtype=bool)
        for temp in self.masks[target]:
            mask |= temp
        return mask

    def getModifiedPredictionMask(self) -> NDArray[np.uint8]:
        """
            Get ready prediction mask with all processing
        """
        pred = self.predTop[0].copy()
        for target in self.masks.keys():
            mask = self.getMask(target)
            pred[mask] = target
        return pred


def getPredictionMasks(images: list[Image.Image]) -> list[NDArray[np.uint8]]:
    """
        Get prediction masks of document image with defined postprocessing
    """
    preds = []
    res = UNetModelManager.getBatchPredictions(images)
    mask = Masks()
    predTopBatch, predLogitsBatch = res
    for predTop, predLogits in zip(predTopBatch, predLogitsBatch):
        mask.passPred(predTop, predLogits)
        # mask.addMaskF(DocType.FORMULA,DocType.BACKGROUND,3)
        # mask.addMaskF(DocType.TEXT,DocType.BACKGROUND,2)
        # mask.addMaskS(DocType.FORMULA,DocType.TEXT,DocType.BACKGROUND,2)
        # mask.addMaskF(DocType.TITLE,DocType.BACKGROUND,2)
        # mask.addMaskS(DocType.TEXT,DocType.TITLE,DocType.BACKGROUND,2)
        # mask.addMaskS(DocType.TEXT,DocType.FORMULA,DocType.BACKGROUND,1.5)
        # mask.addMaskF(DocType.IMAGE,DocType.FORMULA,3)
        # mask.addMaskF(DocType.IMAGE,DocType.TEXT,2)
        preds.append(mask.getModifiedPredictionMask())
    return preds
