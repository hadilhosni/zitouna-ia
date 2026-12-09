from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class RetrievalConfig:
    model_name: str
    top_k: int
    min_score: float
    documents_dir: str = "data/documents/arabe"
    use_translation: bool = False


@dataclass(frozen=True)
class VisionConfig:
    image_size: int
    min_confidence: float
    classes: tuple[str, ...]


@dataclass(frozen=True)
class SafetyConfig:
    refuse_outside_corpus: bool
    prohibit_pesticide_dosage: bool
    max_context_chars: int


@dataclass(frozen=True)
class AppConfig:
    retrieval: RetrievalConfig
    vision: VisionConfig
    safety: SafetyConfig


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return AppConfig(
        RetrievalConfig(**raw["retrieval"]),
        VisionConfig(
            image_size=raw["vision"]["image_size"],
            min_confidence=raw["vision"]["min_confidence"],
            classes=tuple(raw["vision"]["classes"]),
        ),
        SafetyConfig(**raw["safety"]),
    )
