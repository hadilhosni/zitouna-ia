from src.asr import TranscriptionResult, normalize_darija


def test_normalize_darija_preserves_content() -> None:
    assert normalize_darija("شنوة   هاذي؟") == "شنوة هاذي?"


def test_low_quality_detection() -> None:
    result = TranscriptionResult("x", "ar", 1.0, -1.5, 0.1, 1)
    assert result.quality == "low"
    assert result.accepted is False
