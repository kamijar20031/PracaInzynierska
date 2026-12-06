from segmenty.UNet.consts import *
from utils.consts import *

OCR_HEIGHT = 32
OCR_WIDTH = 1024

OCR_MODEL = PROJECT_ROOT / "pipeline" / "modelOCR.pt"
UNET_MODEL = PROJECT_ROOT / "pipeline" / "modelSegments.pt"
VOCAB_FILE = PROJECT_ROOT / "pipeline" / "vocab.pkl"