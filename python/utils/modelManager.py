import torch


class ModelManager:
    """
        Base class for model managers,
        from which the derived classes inherit the shared device
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
