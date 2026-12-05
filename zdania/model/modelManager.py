from utils.modelManager import ModelManager
import torch
from zdania.utils.model import CTCDecode, decodeText, prepareImage
import pickle
from zdania.model.model import OCRModel
from html import escape

class OCRModelManager(ModelManager):
    model = None
    @classmethod
    def init(cls, modelFile, vocabFile):
        char_to_idx = {}
        with open(vocabFile, "rb") as f:
            char_to_idx = pickle.load(f)
        idx_to_char = {idx: char for char, idx in char_to_idx.items()}
        idx_to_char[0] = "<BLANK>"
        model = OCRModel(len(char_to_idx) + 1)
        model.load_state_dict(torch.load(modelFile, map_location=cls.device))
        model.to(cls.device)
        model.eval()
        cls.decodeDict = idx_to_char
        cls.model = model
        print("Initialized OCR Model")

    @classmethod
    def prepareImageBatches(cls, paths):
        tensors = []
        for path in paths:
            img = prepareImage(path)
            tensors.append(img)
        batch = torch.cat(tensors, dim=0).to(cls.device)
        return batch

    @classmethod
    def getTextFromImages(cls, images):
        batch = cls.prepareImageBatches(images)
        with torch.no_grad():
            output = cls.model(batch)
            predictions = output.argmax(dim=2)
            predictions = predictions.cpu().numpy()
        texts = []
        for prediction in predictions:
            tokens = CTCDecode(prediction)
            texts.append(escape(decodeText(tokens, cls.decodeDict)))
        return texts