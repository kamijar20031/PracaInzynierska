from PIL import ImageEnhance, ImageFilter, Image
import random
import numpy as np


def randomBrightness(image: Image.Image) -> Image.Image:
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
    return image


def randomRotate(image: Image.Image) -> Image.Image:
    image = image.rotate(random.uniform(-3, 3))
    return image


def randomContrast(image: Image.Image) -> Image.Image:
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
    return image


def randomNoise(image: Image.Image) -> Image.Image:
    arr = np.asarray(image).astype(np.float32)
    noise = np.random.normal(0, random.uniform(2, 12), arr.shape)
    arr = np.clip(arr + noise, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def randomBlur(image: Image.Image) -> Image.Image:
    if random.random() > 0.5:
        return image.filter(ImageFilter.GaussianBlur(
            radius=random.uniform(0.1, 0.5)))
    return image


def randomSharpen(image: Image.Image) -> Image.Image:
    return ImageEnhance.Sharpness(image).enhance(random.uniform(0.5, 2.0))
