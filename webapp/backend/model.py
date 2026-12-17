from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


EMBEDDING_DIMENSION = 128


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p),
            (x.shape[-2], x.shape[-1]),
        )
        return pooled.pow(1.0 / self.p)


class ArcFaceClassifier(nn.Module):
    def __init__(
        self,
        dim: int,
        classes: int,
        scale: float = 16.0,
        margin: float = 0.1,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def forward(
        self,
        embedding: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cosine = F.normalize(embedding, dim=1) @ F.normalize(
            self.weight,
            dim=1,
        ).t()
        if labels is not None:
            target = cosine.gather(1, labels[:, None]).clamp(
                -1 + 1e-6,
                1 - 1e-6,
            )
            target = torch.cos(torch.acos(target) + self.margin)
            cosine = cosine.clone()
            cosine.scatter_(1, labels[:, None], target.to(cosine.dtype))
        return cosine * self.scale


class OurDELGVariant(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.global_pool = GeM()
        self.global_projection = nn.Linear(512, EMBEDDING_DIMENSION)
        self.global_classifier = ArcFaceClassifier(EMBEDDING_DIMENSION, classes)
        self.attention_head = nn.Sequential(
            nn.Conv2d(128, 32, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Softplus(),
        )
        self.local_projection = nn.Conv2d(128, 64, 1)
        self.local_reconstruction = nn.Conv2d(64, 128, 1)
        self.local_classifier = nn.Linear(64, classes)

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        backbone = self.backbone
        features = backbone.relu(backbone.bn1(backbone.conv1(images)))
        features = backbone.maxpool(features)
        features = backbone.layer1(features)
        shallow = backbone.layer2(features)
        deep = backbone.layer4(backbone.layer3(shallow))

        global_embedding = F.normalize(
            self.global_projection(self.global_pool(deep).flatten(1)),
            dim=1,
        )
        global_logits = self.global_classifier(global_embedding, labels)

        local_input = shallow.detach()
        attention = self.attention_head(local_input)
        local_code = self.local_projection(local_input)
        local_descriptor = F.normalize(local_code, dim=1)
        weights = attention / (
            attention.sum(dim=(2, 3), keepdim=True) + 1e-6
        )
        local_embedding = F.normalize(
            (local_descriptor * weights).sum(dim=(2, 3)),
            dim=1,
        )
        return {
            "global_embedding": global_embedding,
            "global_logits": global_logits,
            "local_embedding": local_embedding,
        }


def state_dict_from_checkpoint(value: Any) -> Mapping[str, torch.Tensor]:
    if not isinstance(value, Mapping):
        raise TypeError("Checkpoint must contain a state-dictionary mapping.")

    for key in ("model_state_dict", "state_dict"):
        nested = value.get(key)
        if isinstance(nested, Mapping):
            value = nested
            break

    if not isinstance(value, Mapping):
        raise TypeError("Checkpoint state dictionary is not a mapping.")

    state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in value.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("Checkpoint state dictionary contains invalid entries.")
        normalized_key = key[7:] if key.startswith("module.") else key
        state_dict[normalized_key] = tensor
    return state_dict
