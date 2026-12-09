from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torchvision import models, transforms


ARABIC_CLASS_LABELS = {
    "Saglikli": "سليم / صحي",
    "Kus_Gozu_Mantari": "مرض عين الطاووس",
    "Pas_Akari": "سوس الصدأ",
}


def arabic_label(label: str) -> str:
    return ARABIC_CLASS_LABELS.get(label, label)


def build_model(class_count: int) -> torch.nn.Module:
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, class_count)
    return model


def predict(image: Image.Image, model_path: str | Path, classes: Sequence[str]) -> tuple[str, float]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    classes = tuple(checkpoint.get("classes", classes))
    model = build_model(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with torch.inference_mode():
        probabilities = torch.softmax(model(transform(image.convert("RGB")).unsqueeze(0)), dim=1)[0]
    confidence, index = torch.max(probabilities, dim=0)
    return classes[int(index)], float(confidence)
