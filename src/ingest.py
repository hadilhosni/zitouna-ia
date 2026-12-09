from __future__ import annotations

import argparse
from .config import load_config
from .rag import LocalIndex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", default=None)
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    documents_dir = args.documents or config.retrieval.documents_dir
    LocalIndex.build(documents_dir, args.index, config.retrieval.model_name)
    print(f"Index local créé depuis {documents_dir}.")


if __name__ == "__main__":
    main()
