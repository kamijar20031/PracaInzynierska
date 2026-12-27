from utils.modelManager import ModelManager
import torch
from zdania.utils.model import CTCDecode, decodeText, prepareImage
import pickle
from zdania.model.model import OCRModel
from html import escape
from PIL import Image
from threading import Lock


class OCRModelManager(ModelManager):
    """
        Class that manages the OCR model
    """
    inferenceLock = Lock()
    model: OCRModel | None = None
    decodeDict: dict[int, str] | None = None

    @classmethod
    def init(cls, modelFile: str, vocabFile: str) -> None:
        """
            Initialize the model and manager
        """
        char_to_idx: dict[str, int] = {}
        with open(vocabFile, "rb") as f:
            char_to_idx = pickle.load(f)
        idx_to_char: dict[int, str] = {
            idx: char for char, idx in char_to_idx.items()
        }
        idx_to_char[0] = "<BLANK>"
        model = OCRModel(len(char_to_idx) + 1)
        model.to(cls.device)
        model.load_state_dict(torch.load(modelFile, map_location=cls.device))
        model.eval()
        # model.compile()
        cls.decodeDict = idx_to_char
        cls.model = model
        print("Initialized OCR Model")

    @classmethod
    def prepareImageBatches(cls, images: list[Image.Image]) -> torch.Tensor:
        """
            Batching the images from a list
        """
        tensors: list[torch.Tensor] = []
        for img in images:
            imgT = prepareImage(img)
            tensors.append(imgT)
        batch = torch.cat(tensors, dim=0).to(cls.device)
        return batch

    @classmethod
    def getTextFromImages(cls, images: list[Image.Image]) -> list[str]:
        """
            Use the model and CTCDecode to get text from an image batch
        """
        if cls.model is None:
            raise RuntimeError("Model not initialized")
        if cls.decodeDict is None:
            raise RuntimeError("Decoding dictionairy not initialized")
        batch = cls.prepareImageBatches(images)
        with cls.inferenceLock:
            with torch.inference_mode():
                output = cls.model(batch)
                predictions = output.argmax(dim=2)
                predictions = predictions.cpu().numpy()
        texts: list[str] = []
        for prediction in predictions:
            tokens = CTCDecode(prediction)
            texts.append(escape(decodeText(tokens, cls.decodeDict)))
        return texts
