from __future__ import annotations

from pathlib import Path


def speak_local(text: str, output_path: str | Path) -> Path:
    """Synthétise avec Windows SAPI via pyttsx3, sans réseau."""
    try:
        import pyttsx3
    except ImportError as exc:
        raise RuntimeError("Installez pyttsx3 pour activer le TTS local.") from exc
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty("voices")
    except Exception as exc:
        raise RuntimeError(
            "Le moteur TTS Windows SAPI est indisponible dans cet environnement."
        ) from exc
    arabic = next(
        (voice for voice in voices if "ar" in f"{voice.id} {voice.name}".lower()),
        None,
    )
    if arabic is None:
        raise RuntimeError("Aucune voix arabe Windows n'est installée.")
    engine.setProperty("voice", arabic.id)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    engine.save_to_file(text, str(output))
    engine.runAndWait()
    if not output.is_file():
        raise RuntimeError(f"Le TTS local n'a pas produit {output}.")
    return output
