from pipeline.consts import UNET_MODEL, OCR_MODEL, VOCAB_FILE
from segmenty.UNet.inferenceUtils.masks import getPredictionMasks
from pipeline.utils.page import Page
from pipeline.utils.docs import Document
from segmenty.UNet.model.modelManager import UNetModelManager
from zdania.model.modelManager import OCRModelManager
import pymupdf
from utils.messages import Message, MessageTypes
from PIL import Image
from pathlib import Path
from typing import Callable
from numpy.typing import NDArray
import numpy as np


def getImagesFromFile(
        inputPath: Path,
        callback: Callable[[Message], None] | None
        ) -> list[Image.Image]:
    """
        Helper function that loads an image from a file
    """
    doc: pymupdf.Document = pymupdf.open(f"{inputPath}")
    images = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        pix = page.get_pixmap(dpi=150)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        images.append(image)
        if callback:
            progress = i/len(doc)
            msg = Message(MessageTypes.LoadingPDF, progress)
            callback(msg)
    return images


class OCRPipeline:

    def __init__(self):
        UNetModelManager.init(UNET_MODEL)
        OCRModelManager.init(OCR_MODEL, VOCAB_FILE)

    def process(
            self,
            inputPath: Path,
            outputPath: Path,
            callback: Callable[[Message], None] | None = None
            ) -> str:
        """
            Processing each page of the document and creating the epub file.
        """
        batchSize = 16
        pages: list[Page] = []
        imgs: list[Image.Image] = getImagesFromFile(inputPath, callback)
        for i in range(0, len(imgs), batchSize):
            batched: list[Image.Image] = imgs[i:i+batchSize]
            preds: list[NDArray[np.uint8]] = getPredictionMasks(batched)
            for j, (pred, img) in enumerate(zip(preds, batched)):
                page = Page(img, pred)
                page.processImage()
                pages.append(page)
                if callback:
                    progress = (i+j)/(len(imgs))
                    msg = Message(MessageTypes.ParsingPages, progress)
                    callback(msg)
        document = Document(pages, outputPath)
        document.process(callback)
        if callback:
            msg = Message(MessageTypes.SavingEpub, 0)
            callback(msg)
        return document.createEBook()
