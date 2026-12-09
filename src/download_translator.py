from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .translation import DERJA_LANGUAGE, MODEL_ID, MODEL_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(MODEL_DIR))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        src_lang=DERJA_LANGUAGE,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    tokenizer.save_pretrained(output)
    model.save_pretrained(output)
    print(f"Modèle de traduction local prêt dans : {output}")


if __name__ == "__main__":
    main()
