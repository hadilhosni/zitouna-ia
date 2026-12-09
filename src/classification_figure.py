from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.vision import build_model


ROOT = Path(__file__).resolve().parent.parent
CLASS_LABELS = {
    "Kus_Gozu_Mantari": "Œil de paon",
    "Pas_Akari": "Acarien (Pas Akari)",
    "Saglikli": "Feuille saine",
}
COLORS = ["#d94b4b", "#3978c5", "#3b9363", "#9b59b6", "#d18b2c"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère une projection 2D des classes et des frontières du CNN."
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "test")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "olive_cnn.pt")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "report_visuals" / "classification.png"
    )
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(args.data, transform=transform)
    if len(dataset) < 2:
        raise ValueError("Le jeu d'images doit contenir au moins deux images.")

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    classes = tuple(checkpoint["classes"])
    if tuple(dataset.classes) != classes:
        raise ValueError(
            "Les classes du jeu d'images ne correspondent pas à celles du modèle."
        )

    model = build_model(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    encoder = torch.nn.Sequential(*list(model.children())[:-1])
    classifier = list(model.children())[-1]
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.inference_mode():
        for images, targets in loader:
            embeddings.append(encoder(images).flatten(start_dim=1).numpy())
            labels.append(targets.numpy())

    features = np.concatenate(embeddings)
    actual = np.concatenate(labels)
    mean = features.mean(axis=0)
    centered = features - mean
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    components = components[:2]
    points = centered @ components.T
    predicted = np.concatenate([
        classifier(torch.from_numpy(batch)).argmax(dim=1).numpy()
        for batch in np.array_split(features, max(1, (len(features) + 255) // 256))
    ])

    padding = np.maximum(np.ptp(points, axis=0) * 0.08, 1.0)
    x_values = np.linspace(points[:, 0].min() - padding[0],
                           points[:, 0].max() + padding[0], 240)
    y_values = np.linspace(points[:, 1].min() - padding[1],
                           points[:, 1].max() + padding[1], 240)
    xx, yy = np.meshgrid(x_values, y_values)
    grid_points = np.column_stack((xx.ravel(), yy.ravel()))
    grid_features = torch.from_numpy(grid_points @ components + mean).float()
    with torch.inference_mode():
        regions = classifier(grid_features).argmax(dim=1).numpy().reshape(xx.shape)

    colors = COLORS[:len(classes)]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.contourf(
        xx, yy, regions,
        levels=np.arange(-0.5, len(classes) + 0.5, 1),
        cmap=ListedColormap(colors),
        alpha=0.16,
    )
    if len(classes) > 1:
        ax.contour(
            xx, yy, regions,
            levels=np.arange(0.5, len(classes) - 0.5, 1),
            colors="#333333",
            linewidths=0.8,
            alpha=0.7,
        )

    for index, class_name in enumerate(classes):
        selected = actual == index
        correct = selected & (predicted == actual)
        incorrect = selected & (predicted != actual)
        ax.scatter(
            points[correct, 0], points[correct, 1],
            s=26, facecolors="none", edgecolors=colors[index],
            linewidths=1.1, label=CLASS_LABELS.get(class_name, class_name),
        )
        if incorrect.any():
            ax.scatter(
                points[incorrect, 0], points[incorrect, 1],
                s=30, marker="x", color=colors[index], linewidths=1.2,
            )

    class_handles, _ = ax.get_legend_handles_labels()
    marker_handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor="#333333", label="Prédiction correcte"),
        Line2D([], [], marker="x", linestyle="none", color="#333333",
               label="Erreur de classification"),
    ]
    ax.legend(handles=class_handles + marker_handles, loc="best", fontsize=9)
    variance = singular_values[:2] ** 2 / np.sum(singular_values ** 2) * 100
    ax.set_xlabel(f"Composante principale 1 ({variance[0]:.1f} %)")
    ax.set_ylabel(f"Composante principale 2 ({variance[1]:.1f} %)")
    ax.set_title(
        "Classification CNN des maladies de l'olivier\n"
        "Zones : décisions du modèle dans le plan PCA"
    )
    ax.grid(alpha=0.15)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"Figure créée : {args.output}")


if __name__ == "__main__":
    main()
