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
from concurrent.futures import ThreadPoolExecutor
import torch
import os

torch.backends.cudnn.benchmark = True
if (cpu := os.cpu_count()) is not None:
    torch.set_num_threads(cpu)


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


def processPage(img: Image.Image, pred: NDArray[np.uint8]) -> Page:
    """
            Simple helper to pass the into the ThreadPool
    """
    page = Page(img, pred)
    page.processImage()
    return page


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

        with ThreadPoolExecutor(max_workers=4) as executor:
            for i in range(0, len(imgs), batchSize):
                batched = imgs[i:i + batchSize]
                preds = getPredictionMasks(batched)
                futures = [
                    executor.submit(processPage, img, pred)
                    for img, pred in zip(batched, preds)]
                for j, future in enumerate(futures):
                    page = future.result()
                    pages.append(page)
                    if callback:
                        progress = (i + j + 1) / len(imgs)
                        callback(Message(MessageTypes.ParsingPages, progress))

        document = Document(pages, outputPath)
        document.process(callback)
        if callback:
            msg = Message(MessageTypes.SavingEpub, 0)
            callback(msg)
        return document.createEBook()
