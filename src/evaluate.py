from __future__ import annotations

import argparse
from pathlib import Path
import json
from .rag import LocalIndex
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="evaluation/questions.json")
    parser.add_argument("--index", default="data/index")
    args = parser.parse_args()
    config = load_config()
    index = LocalIndex(args.index, config.retrieval.model_name)
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    output = []
    for case in cases:
        hits = index.search(case["question"], config.retrieval.top_k)
        top = hits[0][1] if hits else 0.0
        output.append({"id": case["id"], "expected_refusal": case["expected_refusal"],
                       "top_score": top, "refused": top < config.retrieval.min_score})
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
