from zdania.utils.consts import *
from PIL import Image, ImageEnhance
import torchvision.transforms.functional as functional
import numpy as np
import random
import torch

def CTCDecode(sequence: str, blank: int = 0) -> list[int]:
    """
        Decoding function that removes extra-repeating
        charactersfrom model output
    """
    decoded: list[int] = []
    previous: int | None = None
    for token in sequence:
        tokenInt = int(token)
        if tokenInt == blank:
            previous = tokenInt
            continue
        if tokenInt == previous:
            continue
        decoded.append(tokenInt)
        previous = tokenInt
    return decoded

def decodeText(tokens: list[int], idx_to_char: dict[int, str]) -> str:
    """
        Decode text from integer token code
    """
    chars: list[str] = []
    for token in tokens:
        chars.append(idx_to_char[token])
    return "".join(chars)

def resizeWithPad(image: Image.Image) -> Image.Image:
    """
        Resize and pad the image to prepare it for OCR model input dimensions
    """
    w, h = image.size
    scale = min(width/w, height/h)
    w, h = int(w*scale), int(h*scale)
    imageTemp = image.resize((w,h), Image.Resampling.BILINEAR)
    image = Image.new("RGB", (width, height), (255,255,255))
    x, y = (width - w)/2, (height - h)/2
    image.paste(imageTemp, (int(x), int(y)))
    return image

def prepareImage(image: Image.Image) -> torch.Tensor:
    """
        Prepare the image for the OCR model
    """
    image = resizeWithPad(image)
    img: torch.Tensor = functional.to_tensor(image)
    img = img.unsqueeze(0)
    return img