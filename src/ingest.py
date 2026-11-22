from __future__ import annotations

import argparse
from .config import load_config
from .rag import LocalIndex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", default="data/documents")
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    LocalIndex.build(args.documents, args.index, config.retrieval.model_name)
    print("Index local créé.")


if __name__ == "__main__":
    main()
