from __future__ import annotations

from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_visuals"
OUT.mkdir(exist_ok=True)
CLASSES = ["Kus_Gozu_Mantari", "Pas_Akari", "Saglikli"]
ARABIC = ["عين الطاووس", "سوس الصدأ", "سليم"]
SPLITS = ["train", "val", "test"]
COLORS = ["#235b3e", "#73802d", "#b58b3c"]


def counts() -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for label in CLASSES:
        result[label] = [
            len(list((ROOT / "data" / split / label).glob("*.jpg")))
            for split in SPLITS
        ]
    return result


def class_distribution() -> None:
    data = counts()
    x = np.arange(len(CLASSES))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 5))
    for index, split in enumerate(SPLITS):
        values = [data[label][index] for label in CLASSES]
        bars = ax.bar(x + (index - 1) * width, values, width, label=split,
                      color=COLORS[index])
        ax.bar_label(bars, padding=2, fontsize=9)
    ax.set_xticks(x, ARABIC)
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Distribution des images par classe et par ensemble")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "class_distribution.png", dpi=180)
    plt.close(fig)


def samples() -> None:
    random.seed(7)
    fig, axes = plt.subplots(3, 4, figsize=(10, 7))
    for row, label in enumerate(CLASSES):
        paths = list((ROOT / "data" / "train" / label).glob("*.jpg"))
        selected = random.sample(paths, 4)
        for col, path in enumerate(selected):
            image = Image.open(path).convert("RGB")
            axes[row, col].imshow(image)
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel(ARABIC[row], fontsize=11)
    fig.suptitle("Exemples d'images utilisées pour l'entraînement", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "training_samples.png", dpi=180)
    plt.close(fig)


def confusion_matrix() -> None:
    matrix = np.array([[311, 15, 74], [22, 123, 155], [19, 18, 233]])
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="YlGn", vmin=0)
    fig.colorbar(image, ax=ax, label="Nombre d'images")
    ax.set_xticks(range(3), ARABIC)
    ax.set_yticks(range(3), ARABIC)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion — jeu de test")
    for row in range(3):
        for col in range(3):
            ax.text(col, row, matrix[row, col], ha="center", va="center",
                    color="white" if matrix[row, col] > 170 else "#1f2d20",
                    fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def training_curves() -> None:
    epochs = [1, 2, 3]
    train_loss = [0.5689, 0.4410, 0.3853]
    val_loss = [0.6675, 0.7343, 0.5537]
    val_accuracy = [0.7531, 0.6490, 0.7724]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, train_loss, marker="o", label="Perte entraînement", color="#235b3e")
    axes[0].plot(epochs, val_loss, marker="o", label="Perte validation", color="#b58b3c")
    axes[0].set_title("Courbe de perte")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(epochs, val_accuracy, marker="o", color="#73802d")
    axes[1].set_title("Précision validation")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Historique du meilleur entraînement enregistré", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=180)
    plt.close(fig)


def performance() -> None:
    labels = ["Validation\n(best)", "Test"]
    values = [0.7724, 0.6876]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=["#235b3e", "#73802d"], width=0.5)
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in values], padding=4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Performance globale du classifieur")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "performance.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    class_distribution()
    samples()
    confusion_matrix()
    training_curves()
    performance()
    print(f"Figures créées dans {OUT}")
