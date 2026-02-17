import torch
from torch import nn

class MLPScorer(nn.Module):
    """
    Inference-only(Not for Training) MLP for "risk scoring".
    Input:  (B, d) float tensor
    Output: (B, 1) logits (you can sigmoid later to get 0..1)
    """
    def __init__(self, input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)   # OK to keep; disabled in eval()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x expected shape: [B, d]
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)               # does nothing in eval()
        logits = self.fc2(x)              # shape: [B, 1]
        return logits


def load_mlp_model(*, input_dim: int, device: str, dtype: torch.dtype, seed: int | None = 0) -> nn.Module:
    """
    Creates a model for inference (no training).
    Returns a model ready for forward passes.
    """
    if seed is not None:
        torch.manual_seed(seed)  # makes random init reproducible across runs

    model = MLPScorer(input_dim=input_dim)
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


class CNNMnist(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1,
                               out_channels=32,
                               kernel_size=3, padding=1)

        self.conv2 = nn.Conv2d(in_channels=32,
                               out_channels=64,
                               kernel_size=3, padding=1)

        self.pooling = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(7 * 7 * 64, 256)
        self.fc2 = nn.Linear(256, 10)

        self.dropout25 = nn.Dropout(p=0.25)
        self.dropout50 = nn.Dropout(p=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        data = self.conv1(data)
        data = torch.relu(data)
        data = self.pooling(data)
        data = self.dropout25(data)

        data = self.conv2(data)
        data = torch.relu(data)
        data = self.pooling(data)
        data = self.dropout25(data)

        data = data.flatten(1)

        data = self.fc1(data)
        data = torch.relu(data)
        data = self.dropout50(data)

        logits = self.fc2(data)

        return logits

def load_cnn_model(*, device: str, dtype: torch.dtype, seed: int | None = 0) -> nn.Module:
    if seed is not None:
        torch.manual_seed(seed)  # makes random init reproducible across runs

    model = CNNMnist()
    model.to(device=device, dtype=dtype)
    model.eval()
    return model