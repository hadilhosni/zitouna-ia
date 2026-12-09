from __future__ import annotations

import argparse
from pathlib import Path
import json
from .config import load_config
from .domain import detect_intent, enrich_query
from .rag import LocalIndex, grounded_answer
from .translation import LocalTranslator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="evaluation/questions.json")
    parser.add_argument("--index", default="data/index")
    args = parser.parse_args()
    config = load_config()
    index = LocalIndex(args.index, config.retrieval.model_name)
    translator = LocalTranslator() if config.retrieval.use_translation else None
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    output = []
    for case in cases:
        if translator is not None:
            french_question = translator.to_french(case["question"])
            retrieval_query = f"{case['question']} {french_question}"
            translate_callback = translator.to_derja
        else:
            retrieval_query = case["question"]
            translate_callback = None
        intent = detect_intent(retrieval_query)
        query = enrich_query(
            retrieval_query,
            intent,
            use_arabic_hint=translator is None,
        )
        hits = index.search(query, config.retrieval.top_k)
        response = grounded_answer(
            case["question"],
            hits,
            config.retrieval.min_score,
            config.safety.max_context_chars,
            intent.introduction,
            intent.dosage_sensitive and config.safety.prohibit_pesticide_dosage,
            retrieval_query=query,
            translate_to_derja=translate_callback,
        )
        output.append({"id": case["id"], "expected_refusal": case["expected_refusal"],
                       "score": response["score"], "refused": response["refused"],
                       "correct": response["refused"] == case["expected_refusal"]})
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
