import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as functional
from torch.utils.data import Dataset, random_split, Subset
import numpy as np
from zdania.utils.model import resizeWithPad
from typing import Callable
from numpy.typing import NDArray


# Ładowanie danych
class OCRDataset(Dataset):

    def __init__(self,
                 _transforms: list[Callable[[Image.Image],
                                   Image.Image]] | None = None) -> None:
        temp: list[Callable[[Image.Image], Image.Image]] = _transforms or []
        self._loadDataset()
        self._arrangeDataset()
        self._prepareEncoding()
        self._transforms = transforms.Compose([*temp])

    def __len__(self) -> int:
        return len(self.paths)

    def _prepareEncoding(self) -> None:
        """
            Prepare proper encoding/decoding dictionairies
        """
        self.idx_to_char: dict[int, str] = {0: "<BLANK>"}
        for id, char in enumerate(sorted(self.vocab), start=1):
            self.idx_to_char[id] = char
        self.char_to_idx: dict[str, int] = {
                char: idx
                for idx, char in self.idx_to_char.items()
                if char != "<BLANK>"
            }

    def _loadDataset(self) -> None:
        """
            Load text and image path data stored in the dataset file
        """
        self.dataset: list[tuple[str, str]] = []
        self.vocab: set[str] = set()
        self.maxLength: int = 0
        words = open("words.txt", "r").readlines()
        for line in words:
            splitS = line.split(" ----- ")
            file = splitS[1].rstrip('\n')
            label = splitS[0].rstrip('\n')
            self.dataset.append((file, label))
            self.vocab.update(list(label))
            if len(label) > self.maxLength:
                self.maxLength = len(label)

    def _arrangeDataset(self) -> None:
        """
            Divide the dataset into paths and labels
        """
        self.paths: NDArray[np.str_] = np.array([
                x[0] for x in self.dataset
            ],
            dtype=str)
        self.labels: NDArray[np.str_] = np.array([
                x[1] for x in self.dataset
            ],
            dtype=str)

    def split(
              self,
              rate: float
             ) -> list[Subset[tuple[torch.Tensor,
                                    torch.Tensor]]]:
        """
            Training/validation split
        """
        train_size: int = int(rate * self.__len__())
        val_size: int = self.__len__() - train_size
        return random_split(self, [train_size, val_size])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
            Magic method for getting a single item from the dataset
        """
        path: str = self.paths[idx]
        label: str = self.labels[idx]
        torchlabel = torch.tensor([
                self.char_to_idx[c] for c in label
            ],
            dtype=torch.long)
        image = Image.open(path).convert("RGB")
        image = resizeWithPad(image)
        image = self._transforms(image)
        image = functional.to_tensor(image)
        return image, torchlabel


# Model

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1)
        )

    def forward(self, x) -> torch.Tensor:
        return self.block(x)


class OCRModel(nn.Module):
    def __init__(self, num_classes) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            # Wzor: Out = floor((In + 2Pad - Ker)/Stride) + 1
            # 1024x32
            ConvBlock(3, 16),
            ConvBlock(16, 32),
            # 1024 x 32
            nn.MaxPool2d((2, 2)),
            # 512 x 16
            ConvBlock(32, 64),
            ConvBlock(64, 96),
            # 512 x 16
            ConvBlock(96, 128),
            ConvBlock(128, 256),
            nn.MaxPool2d((2, 2)),
            # 256 x 8
            ConvBlock(256, 512),
        )
        self.blstm = nn.LSTM(
            input_size=512,
            hidden_size=512,
            batch_first=True,
            bidirectional=True,
            num_layers=1
        )
        self.blstm2 = nn.LSTM(
            input_size=1024,
            hidden_size=256,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, num_classes)
        self.pool = nn.AdaptiveAvgPool2d((1, None))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
            Forward function for the forward pass
        """
        x = self.cnn(x)
        x = self.pool(x)
        batch, channels, height, width = x.shape
        x = x.permute(0, 3, 1, 2)
        x = x.reshape(batch, width, channels*height)
        # BLSTM dostaje: batch, sequence_width, sequence_parameters
        x, _ = self.blstm(x)
        x = self.dropout(x)
        x, _ = self.blstm2(x)
        x = self.dropout(x)
        x = self.fc(x)
        # Funkcja liniowa zwraca: batch, sequence_width, klasy (litery)
        return x
