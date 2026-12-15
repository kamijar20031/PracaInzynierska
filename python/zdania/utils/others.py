import torch
from zdania.utils.model import decodeText, CTCDecode
import editdistance
from typing import Sequence


def collate_fn(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, ...]
]:
    """
        Helper that packs image and labels into batches
        (it's needed as labels have different legnths)
    """
    images, labels = zip(*batch)
    imagesT = torch.stack(images)
    label_lengths = torch.tensor(
        [len(label) for label in labels],
        dtype=torch.long
    )
    labelsConcat = torch.cat(labels)
    return imagesT, labelsConcat, label_lengths, labels


def calculateCer(outputs: torch.Tensor, labels: torch.Tensor,
                 idx_to_char: dict[int, str], blank: int = 0) -> float:
    """
        Calculate Character Error Rate using editdistance
    """
    predictions = outputs.argmax(dim=2)
    tdistance = 0
    tchars = 0
    for pred, target in zip(predictions, labels):
        pred = pred.cpu().numpy()
        predTokens = CTCDecode(pred, blank)
        predText = decodeText(predTokens, idx_to_char)
        targetTokens = target.tolist()
        targetText = decodeText(targetTokens, idx_to_char)
        tdistance += editdistance.eval(predText, targetText)
        tchars += len(targetText)
    return tdistance / max(tchars, 1)
