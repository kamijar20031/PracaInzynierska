from pathlib import Path
from enum import Enum

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = PROJECT_ROOT / "backend" / "uploads"
RESULT_FOLDER = PROJECT_ROOT / "backend" / "results"

class DocType(Enum):
    BACKGROUND = 0
    TEXT = 1
    FORMULA = 2
    IMAGE = 3
    TITLE = 4
