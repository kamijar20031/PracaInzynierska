from pathlib import Path
from enum import Enum

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER: Path = PROJECT_ROOT / "backend" / "uploads"
RESULT_FOLDER: Path = PROJECT_ROOT / "backend" / "results"


class DocType(Enum):
    """
        Enum class used for document elements
    """
    BACKGROUND = 0
    TEXT = 1
    FORMULA = 2
    IMAGE = 3
    TITLE = 4
