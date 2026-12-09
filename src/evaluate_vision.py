from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .vision import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/test")
    parser.add_argument("--model", default="models/olive_cnn.pt")
    args = parser.parse_args()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(args.data, transform=transform)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    classes = tuple(checkpoint["classes"])
    model = build_model(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    matrix = [[0 for _ in classes] for _ in classes]
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            for actual, predicted in zip(labels.tolist(), predictions.tolist()):
                matrix[actual][predicted] += 1
    total = sum(map(sum, matrix))
    correct = sum(matrix[i][i] for i in range(len(classes)))
    result = {
        "samples": total,
        "accuracy": correct / max(1, total),
        "classes": classes,
        "confusion_matrix": matrix,
    }
    Path("evaluation").mkdir(exist_ok=True)
    Path("evaluation/vision_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
