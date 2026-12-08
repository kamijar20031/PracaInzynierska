import os 
from pipeline.consts import *
from segmenty.UNet.inferenceUtils.masks import getPredictionMasks
from pipeline.utils.page import Page
from utils.others import naturalSort
from pipeline.utils.docs import *
from segmenty.UNet.model.modelManager import UNetModelManager
from zdania.model.modelManager import OCRModelManager
import pymupdf
from utils.messages import *

def getImagesFromFile(inputPath, callback):
    doc = pymupdf.open(f"{inputPath}")
    images = []
    for (i, page) in enumerate(doc):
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

    def process(self, inputPath: Path, outputPath: Path,  callback=None):
        batchSize = 16
        pages = []
        imgs = getImagesFromFile(inputPath, callback)
        for i in range(0, len(imgs), batchSize):
            batched = imgs[i:i+batchSize]
            preds = getPredictionMasks(batched)
            for j, (pred, img) in enumerate(zip(preds, batched)):
                page = Page()
                page.passData(img, pred)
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

