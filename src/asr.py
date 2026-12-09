from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    duration_seconds: float
    average_log_probability: float
    no_speech_probability: float
    segments: int

    @property
    def quality(self) -> str:
        if self.no_speech_probability >= 0.75 or self.average_log_probability < -1.2:
            return "low"
        if self.no_speech_probability >= 0.45 or self.average_log_probability < -0.8:
            return "medium"
        return "good"

    @property
    def accepted(self) -> bool:
        return bool(self.text) and self.quality != "low"


def normalize_darija(text: str) -> str:
    """Normalise uniquement les variantes d'écriture, sans inventer de contenu."""
    normalized = text.replace("؟", "?").replace("،", ",")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _read_audio(audio_path: str | Path, sample_rate: int = 16_000) -> tuple[np.ndarray, float]:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("soundfile est requis pour lire l'audio local WAV.") from exc
    samples, input_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if input_rate != sample_rate:
        from scipy.signal import resample_poly
        samples = resample_poly(samples, sample_rate, input_rate).astype("float32")
    return np.asarray(samples, dtype="float32"), len(samples) / sample_rate


@lru_cache(maxsize=2)
def _load_model(model_path: str):
    import whisper
    return whisper.load_model(model_path, device="cpu")


def transcribe(
    audio_path: str | Path,
    model_size: str = "small",
    model_dir: str | Path = "models/whisper",
) -> TranscriptionResult:
    """Transcrit avec un checkpoint Whisper déjà présent sur le disque.

    Cette fonction ne télécharge aucun poids et ne contacte aucun service réseau.
    """
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError("Installez openai-whisper dans l'environnement local.") from exc

    model_path = Path(model_dir) / f"{model_size}.pt"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Poids Whisper absents: {model_path}. "
            f"Lancez `python -m src.download_whisper --model {model_size}` une fois."
        )
    audio, duration = _read_audio(audio_path)
    model = _load_model(str(model_path.resolve()))
    result = model.transcribe(
        audio,
        language="ar",
        task="transcribe",
        fp16=False,
        temperature=0,
        condition_on_previous_text=False,
        verbose=False,
    )
    segments = result.get("segments", [])
    log_probs = [float(item["avg_logprob"]) for item in segments if "avg_logprob" in item]
    no_speech = [float(item["no_speech_prob"]) for item in segments if "no_speech_prob" in item]
    return TranscriptionResult(
        text=normalize_darija(str(result.get("text", ""))),
        language=str(result.get("language", "ar")),
        duration_seconds=duration,
        average_log_probability=sum(log_probs) / max(1, len(log_probs)),
        no_speech_probability=sum(no_speech) / max(1, len(no_speech)),
        segments=len(segments),
    )
