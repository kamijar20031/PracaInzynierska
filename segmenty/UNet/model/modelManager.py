from segmenty.UNet.model.model import UNETBasedModel
from PIL import Image
import torchvision.transforms.functional as functional
import torch
from segmenty.UNet.consts import *
from utils.modelManager import ModelManager

def prepareImage(path):
    image = Image.open(path).convert("RGB")
    image = image.resize((SIZE, SIZE))
    image = 1.0 - functional.to_tensor(image)
    return image.unsqueeze(0)

# Potem zrob dziedziczenie na ogolnym ModelManager jezeli bedzie potrzebne

class UNetModelManager(ModelManager):
    model = None
    @classmethod
    def init(cls, file):
        model = UNETBasedModel()
        model.to(cls.device)
        model.eval()
        model.load_state_dict(torch.load(file))
        cls.model = model
        print("Initialized UNet Model")

    @classmethod
    def prepareImageBatches(cls, paths):
        tensors = []
        for path in paths:
            img = prepareImage(path)
            tensors.append(img)
        batch = torch.cat(tensors, dim=0).to(cls.device)
        return batch

    @classmethod
    def getBatchPredictions(cls, paths):
        batch = cls.prepareImageBatches(paths)
        with torch.no_grad():
            output = cls.model(batch)
            predLogitsT, predTopT = output.topk(3, dim=1)
            predLogitsBatch = predLogitsT.cpu().numpy()
            predTopBatch = predTopT.cpu().numpy()
        return predTopBatch, predLogitsBatch
