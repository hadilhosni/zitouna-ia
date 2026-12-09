import sys
from types import ModuleType

import pytest

from src.asr import TranscriptionResult, normalize_darija, transcribe


def test_normalize_darija_preserves_content() -> None:
    assert normalize_darija("شنوة   هاذي؟") == "شنوة هاذي?"


def test_low_quality_detection() -> None:
    result = TranscriptionResult("x", "ar", 1.0, -1.5, 0.1, 1)
    assert result.quality == "low"
    assert result.accepted is False


def test_transcribe_defaults_to_small_checkpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "whisper", ModuleType("whisper"))
    (tmp_path / "base.pt").touch()

    with pytest.raises(FileNotFoundError, match="small.pt"):
        transcribe(tmp_path / "question.wav", model_dir=tmp_path)
