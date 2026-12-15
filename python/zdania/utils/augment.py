from PIL import ImageEnhance, Image
import random


def randomBrightness(image: Image.Image) -> Image.Image:
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
    return image


def randomRotate(image: Image.Image) -> Image.Image:
    image = image.rotate(random.uniform(-3, 3))
    return image


def randomSharpen(image: Image.Image) -> Image.Image:
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
    return image
