from __future__ import annotations

import base64
import binascii
from pathlib import Path

import streamlit as st


_component_path = Path(__file__).with_name("audio_recorder_component")
_component = st.components.v2.component(
    name="olive_audio_recorder",
    html=(_component_path / "index.html").read_text(encoding="utf-8"),
    css=(_component_path / "style.css").read_text(encoding="utf-8"),
    js=(_component_path / "index.js").read_text(encoding="utf-8"),
)


def _on_payload_change() -> None:
    pass


def record_audio(*, key: str) -> str | None:
    result = _component(
        default={"payload": None},
        key=key,
        on_payload_change=_on_payload_change,
    )
    return result.payload


def decode_wav_payload(payload: str) -> bytes:
    try:
        audio = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("The recorded audio payload is not valid base64.") from exc
    if len(audio) < 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise ValueError("The recorded audio payload is not a WAV file.")
    return audio
