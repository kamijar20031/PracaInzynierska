import torch.nn.functional as F
import torch
import numpy as np
from numpy.typing import NDArray


def resizePred(
               res: tuple[int, int],
               preNP: NDArray[np.uint8]
              ) -> NDArray[np.uint8]:
    """
        Interpolate the prediction to fit the image size
    """
    w, h = res
    pred = torch.from_numpy(preNP.astype(np.uint8)).float()
    pred = pred[None][None]
    pred = F.interpolate(pred, size=(h, w), mode="nearest-exact")
    prednp = pred[0][0].numpy().astype(np.uint8)
    return prednp
