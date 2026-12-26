from segmenty.UNet.model.model import UNETBasedModel
from PIL import Image
import torchvision.transforms.functional as functional
import torch
from segmenty.UNet.consts import SIZE
from utils.modelManager import ModelManager
import numpy as np
from numpy.typing import NDArray
from threading import Lock

def prepareImage(image: Image.Image) -> torch.Tensor:
    """
        Prepare the image for inference
    """
    image = image.resize((SIZE, SIZE))
    imageTensor = 1.0 - functional.to_tensor(image)
    return imageTensor.unsqueeze(0)


class UNetModelManager(ModelManager):
    """
        Class that manages the UNet model
    """
    model = None
    @classmethod
    def init(cls, file: str) -> None:
        """
            Initialize the model and manager
        """
        model = UNETBasedModel()
        model.to(cls.device)
        model.load_state_dict(torch.load(file, map_location=cls.device))
        model.eval()
        model.compile()
        cls.model = model
        print("Initialized UNet Model")

    @classmethod
    def prepareImageBatches(cls, images: list[Image.Image]) -> torch.Tensor:
        """
            Batching the images from a list
        """
        tensors: list[torch.Tensor] = []
        for img in images:
            imgT = prepareImage(img)
            tensors.append(imgT)
        batch = torch.cat(tensors, dim=0).to(cls.device, memory_format=torch.channels_last)
        return batch

    @classmethod
    def getBatchPredictions(cls,
                            images: list[Image.Image]
                            ) -> tuple[
                                      NDArray[np.float32],
                                      NDArray[np.float32]
                                     ]:
        """
            Get bached predictions
        """
        if cls.model is None:
            raise RuntimeError("Model not initialized")
        batch = cls.prepareImageBatches(images)
        with torch.inference_mode():
            output = cls.model(batch)
            predLogitsT, predTopT = output.topk(3, dim=1)
            predLogitsBatch = predLogitsT.cpu().numpy()
            predTopBatch = predTopT.cpu().numpy()
        return predTopBatch, predLogitsBatch
