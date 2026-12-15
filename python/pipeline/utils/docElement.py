from utils.consts import DocType
from dataclasses import dataclass
from typing import Any


@dataclass
class DocElement:
    """
        Dataclass reserved for defining document element type
        and its location (image, text etc.)
    """
    docType: DocType
    coords: tuple
    data: Any
