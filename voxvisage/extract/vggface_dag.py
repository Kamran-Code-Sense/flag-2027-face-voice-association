"""`vggface_dag`: VGG-Face fc7, the organizers' face features, reproduced.

The organizers' features are VGG-Face (Parkhi et al., 2015) fc7 activations after ReLU on the 224 x 224 face crop,
with BGR input minus the network's mean pixel. The weights are S. Albanie's PyTorch conversion (vgg_face_dag), read
as a plain state dict from a pinned copy on the Hugging Face Hub; their terms allow non-commercial research.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..features import normalize_l2
from .base import Encoder
from .media import open_rgb

REPO = "feng2022/Time-TravelRephotography_vgg_face_dag"
REVISION = "0b09b30d36cb1bae1a20071ae8b56e3384f5aa8e"
FILE = "vgg_face_dag.pt"
MEAN_RGB = (129.186279296875, 104.76238250732422, 93.59396362304688)  # the network's mean pixel, in RGB order
SIZE = 224
# The convolutional part: (inputs, outputs) of a 3 x 3 convolution, or None for a 2 x 2 max pooling. The names are
# those of the weights' state dict.
CONVOLUTIONS = (
    ("conv1_1", 3, 64), ("conv1_2", 64, 64), None,
    ("conv2_1", 64, 128), ("conv2_2", 128, 128), None,
    ("conv3_1", 128, 256), ("conv3_2", 256, 256), ("conv3_3", 256, 256), None,
    ("conv4_1", 256, 512), ("conv4_2", 512, 512), ("conv4_3", 512, 512), None,
    ("conv5_1", 512, 512), ("conv5_2", 512, 512), ("conv5_3", 512, 512), None,
)  # fmt: skip


def build_network():
    """VGG-Face with the state dict's parameter names; its forward pass returns fc7 after ReLU."""
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for layer in CONVOLUTIONS:
                if layer is not None:
                    name, inputs, outputs = layer
                    setattr(self, name, nn.Conv2d(inputs, outputs, 3, padding=1))
            self.fc6, self.fc7, self.fc8 = nn.Linear(25088, 4096), nn.Linear(4096, 4096), nn.Linear(4096, 2622)

        def forward(self, x):
            for layer in CONVOLUTIONS:
                x = nn.functional.max_pool2d(x, 2, 2) if layer is None else torch.relu(getattr(self, layer[0])(x))
            return torch.relu(self.fc7(torch.relu(self.fc6(x.flatten(1)))))

    return Network()


def crop_224(path: str | Path) -> np.ndarray:
    """A face image as a (224, 224, 3) float32 RGB array in [0, 255] (resized bilinearly if it has another size)."""
    from PIL import Image

    image = open_rgb(path)
    if image.size != (SIZE, SIZE):
        image = image.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32)


class VggFaceDag(Encoder):
    name, modality, dim, batch_size = "vggface_dag", "face", 4096, 32

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from huggingface_hub import hf_hub_download

        state = torch.load(hf_hub_download(REPO, FILE, revision=REVISION), map_location="cpu", weights_only=True)
        model = build_network()
        missing, _ = model.load_state_dict(state, strict=False)
        if missing:
            raise ValueError(f"the VGG-Face weights lack {missing[:4]}")
        self.model = model.eval().to(self.device)

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        import torch

        images = [crop_224(path) for path in paths]
        self.load()
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)  # (n, 3, 224, 224), RGB
        x = x.flip(1) - torch.tensor(MEAN_RGB[::-1]).view(1, 3, 1, 1)  # BGR minus the BGR mean pixel
        with torch.inference_mode():
            fc7 = self.model(x.to(self.device))
        return normalize_l2(fc7.float().cpu().numpy())
