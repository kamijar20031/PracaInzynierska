from torchvision import transforms
import torch
from zdania.model.modelManager import OCRModelManager
import os 
from PIL import Image

OCRModelManager.init("model.pt", "vocab.pkl")
imgs = os.listdir("pics")
imgs.sort()
batchSize = 16
for i in range(0, len(imgs), batchSize):
    batched = imgs[i:i+batchSize]
    srcs = [f"pics/{img}" for img in batched]
    images = []
    for src in srcs:
        images.append(Image.open(f"pics/{img}").convert("RGB"))
    texts = OCRModelManager.getTextFromImages(images)
    for img, text in zip(texts, batched):
        print(f"{img} --- {text}")