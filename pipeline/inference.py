import os 
from pipeline.consts import *
from segmenty.UNet.inferenceUtils.masks import Classes, Masks, getPredictionMasks
from pipeline.utils.page import Page
from utils.others import naturalSort
from pipeline.utils.docs import *
from segmenty.UNet.model.modelManager import UNetModelManager
from zdania.model.modelManager import OCRModelManager
import pymupdf

def getImagesFromFile(inputPath):
    doc = pymupdf.open(f"{inputPath}")
    images = []
    for (i, page) in enumerate(doc):
        pix = page.get_pixmap(dpi=150)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        images.append(image)
    return images

class OCRPipeline:

    def __init__(self):
        UNetModelManager.init(UNET_MODEL)
        OCRModelManager.init(OCR_MODEL, VOCAB_FILE)

    def process_pdf(self, inputPath, callback=None):
        batchSize = 16
        pages = []
        imgs = getImagesFromFile(inputPath)
        for i in range(0, len(imgs), batchSize):
            batched = imgs[i:i+batchSize]
            preds = getPredictionMasks(batched)
            for j, (pred, img) in enumerate(zip(preds, batched)):
                page = Page()
                page.passData(img, pred)
                page.processImage()
                pages.append(page)
                if callback:
                    progress = int((i+j)/(len(imgs))*100)
                    callback(progress)
        document = Document(pages)
        document.process()
        return document.createEBook()

