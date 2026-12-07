from pathlib import Path
from enum import Enum

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = PROJECT_ROOT / "backend" / "uploads"
RESULT_FOLDER = PROJECT_ROOT / "backend" / "results"

class DocType(Enum):
    TEXT = 0
    TITLE = 1
    IMAGE = 2
    FORMULA = 3