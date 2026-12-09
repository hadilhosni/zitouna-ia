import base64
import io
import wave

import pytest

from src.audio_recorder import decode_wav_payload


def test_decode_wav_payload_accepts_pcm_wav() -> None:
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\x00\x00")

    assert decode_wav_payload(base64.b64encode(audio.getvalue()).decode("ascii")) == audio.getvalue()


@pytest.mark.parametrize("payload", ["not-base64!", base64.b64encode(b"not wav").decode("ascii")])
def test_decode_wav_payload_rejects_invalid_recordings(payload: str) -> None:
    with pytest.raises(ValueError):
        decode_wav_payload(payload)
