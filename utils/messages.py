from enum import Enum
from dataclasses import dataclass

class MessageTypes(Enum):
    NotStarted = 0
    LoadingPDF = 1
    ParsingPages = 2
    ProcessingEpub = 3
    SavingEpub = 4

@dataclass
class Message:
    messageType: MessageTypes
    progress: float