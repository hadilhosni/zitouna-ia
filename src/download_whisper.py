from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharger une fois les poids Whisper pour usage local.")
    parser.add_argument("--model", default="small", choices=["tiny", "base", "small", "medium"])
    parser.add_argument("--output", default="models/whisper")
    args = parser.parse_args()
    import whisper

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{args.model}.pt"
    if target.exists():
        print(f"Poids déjà présents: {target}")
        return
    model = whisper.load_model(args.model, device="cpu", download_root=str(output))
    del model
    downloaded = output / f"{args.model}.pt"
    if not downloaded.exists():
        raise RuntimeError(f"Le téléchargement n'a pas produit {downloaded}.")
    print(f"Poids locaux prêts: {downloaded}")


if __name__ == "__main__":
    main()
