from __future__ import annotations

import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from .vision import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train")
    parser.add_argument("--val-data", default="data/val")
    parser.add_argument("--output", default="models/olive_cnn.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(args.data, transform=train_transform)
    if not dataset.classes:
        raise ValueError(f"Aucune classe d'image trouvée dans {args.data}.")
    val_dataset = datasets.ImageFolder(args.val_data, transform=eval_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = build_model(len(dataset.classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_state = None
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total += loss.item()
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_count = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                logits = model(images)
                val_loss += float(loss_fn(logits, labels))
                val_correct += int((logits.argmax(dim=1) == labels).sum())
                val_count += labels.numel()
        print(f"epoch={epoch + 1}/{args.epochs} "
              f"train_loss={total / max(1, len(loader)):.4f} "
              f"val_loss={val_loss / max(1, len(val_loader)):.4f} "
              f"val_accuracy={val_correct / max(1, val_count):.4f}")
        if val_correct / max(1, val_count) > best_accuracy:
            best_accuracy = val_correct / max(1, val_count)
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.train()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if best_state is None:
        raise RuntimeError("Aucun checkpoint de validation n'a été produit.")
    torch.save({"state_dict": best_state, "classes": dataset.classes,
                "best_val_accuracy": best_accuracy}, args.output)


if __name__ == "__main__":
    main()
