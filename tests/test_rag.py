from src.rag import (
    Passage,
    _chunks,
    _is_reference_page,
    _lexical_scores,
    grounded_answer,
)
from src.domain import detect_intent, enrich_query


def test_chunks_are_small_and_overlap_without_trailing_fragment() -> None:
    chunks = list(_chunks(" ".join(str(number) for number in range(10)), size=4, overlap=1))
    assert chunks == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]


def test_reference_sections_are_not_indexed_as_answer_content() -> None:
    assert _is_reference_page("Références bibliographiques\nArticle titles...")
    assert not _is_reference_page(
        "Sommaire\nRéférences bibliographiques\nDétails des chapitres..."
    )


def test_pdf_extraction_uses_poppler_layout_and_removes_bidi_controls() -> None:
    from pathlib import Path
    from subprocess import CompletedProcess
    from unittest.mock import patch

    from src.rag import _extract_pdf_pages

    result = CompletedProcess(
        ["pdftotext"],
        0,
        stdout=(
            "\u202bدليل مجاني للفلاحة             FERTINOVA\u202c\n"
            "\u202bالزيتونة تعطي عاما.\u202c\f\u202bالورق أصفر.\u202c\f"
        ),
        stderr="",
    )
    with (
        patch("src.rag.shutil.which", return_value="pdftotext"),
        patch("src.rag.subprocess.run", return_value=result) as run,
    ):
        pages = _extract_pdf_pages(Path("guide.pdf"))

    assert pages == ["الزيتونة تعطي عاما.", "الورق أصفر."]
    assert "-layout" in run.call_args.args[0]


def test_lexical_relevance_prefers_matching_disease_passage() -> None:
    passages = [
        Passage("Irrigation in olive orchards.", "irrigation.pdf", 1),
        Passage("Verticillium wilt is a disease of olive trees.", "disease.pdf", 4),
    ]
    scores = _lexical_scores("olive verticillium disease", passages)
    assert scores[1] > scores[0]


def test_lexical_relevance_does_not_overweight_generic_olive_terms() -> None:
    passages = [
        Passage(
            "Changes in olive tree growth. Olea europaea cultivation references.",
            "references.pdf",
            1,
        ),
        Passage(
            "Les stratégies de lutte contre les principales maladies de l'olivier.",
            "diseases.pdf",
            3,
        ),
    ]
    scores = _lexical_scores(
        "olive tree Olea europaea maladies de l'olivier olive diseases",
        passages,
    )
    assert scores[1] > scores[0]


def test_refuses_when_relevance_is_low() -> None:
    result = grounded_answer("question hors corpus", [(Passage("x", "a.pdf", 1), 0.2)], 0.42)
    assert result["refused"] is True
    assert result["citations"] == []


def test_refuses_non_olive_query_even_when_location_matches_olive_passage() -> None:
    question = "شنوة الشركة اللي تشري طماطم في تونس؟"
    result = grounded_answer(
        question,
        [
            (
                Passage("L'olivier est cultivé dans plusieurs régions de Tunisie.", "guide.pdf", 1),
                0.53,
            )
        ],
        0.5,
        retrieval_query=(
            f"{question} Quelle entreprise achète des tomates en Tunisie ?"
        ),
    )
    assert result["refused"] is True
    assert result["citations"] == []


def test_refuses_ambiguous_cancer_instead_of_generic_disease_answer() -> None:
    result = grounded_answer(
        "مرض السرطان",
        [(Passage("Cancer is a human disease.", "medical.pdf", 1), 0.95)],
        0.42,
    )
    assert result["refused"] is True
    assert "المرض الفطري" not in result["answer"]
    assert result["citations"] == []


def test_refuses_cancer_unless_corpus_mentions_olive_cancer() -> None:
    result = grounded_answer(
        "مرض السرطان في الزيتون",
        [(Passage("Les maladies de l'olivier incluent l'œil de paon.", "guide.pdf", 1), 0.95)],
        0.42,
    )
    assert result["refused"] is True
    assert result["citations"] == []


def test_answers_broad_olive_disease_question_from_matching_passages() -> None:
    passage = Passage(
        "Les maladies de l'olivier comprennent plusieurs agents pathogènes.",
        "guide.pdf",
        12,
    )
    result = grounded_answer("أمراض الزيتون", [(passage, 0.8)], 0.42)
    assert result["refused"] is False
    assert "maladies de l'olivier" in result["answer"]
    assert result["citations"][0]["page"] == 12


def test_uses_high_confidence_nearest_evidence_for_vague_olive_disease_query() -> None:
    result = grounded_answer(
        "مرض غريب في الزيتون",
        [
            (
                Passage(
                    "Les principales maladies de l'olivier affectent les feuilles.",
                    "guide.pdf",
                    12,
                ),
                0.7,
            )
        ],
        0.42,
    )
    assert result["refused"] is False
    assert "أقرب معلومة" in result["answer"]
    assert result["citations"][0]["page"] == 12


def test_accepts_general_disease_query_with_translated_search_hints() -> None:
    result = grounded_answer(
        "أمراض الزيتون",
        [
            (
                Passage(
                    "Les principales maladies de l'olivier touchent les feuilles.",
                    "guide.pdf",
                    12,
                ),
                0.56,
            )
        ],
        0.5,
        retrieval_query=(
            "أمراض الزيتون quelles sont les maladies de l'olivier "
            "symptômes agents pathogènes tableau"
        ),
    )
    assert result["refused"] is False
    assert result["citations"][0]["page"] == 12


def test_broad_disease_query_does_not_become_peacock_eye_only_from_search_hints() -> None:
    question = "أمراض الزيتون"
    retrieval_query = (
        "أمراض الزيتون عين الطاووس اصفرار ورق الزيتون"
    )
    result = grounded_answer(
        question,
        [
            (
                Passage("عين الطاووس في الزيتون تسبب بقعا دائرية.", "guide.pdf", 1),
                0.8,
            ),
            (
                Passage("ذبابة الزيتون تضر بالثمار وتقلل المحصول.", "guide.pdf", 2),
                0.75,
            ),
        ],
        0.4,
        retrieval_query=retrieval_query,
    )

    assert result["refused"] is False
    assert "بقعا دائرية" in result["answer"]
    assert "تضر بالثمار" in result["answer"]
    assert [citation["page"] for citation in result["citations"]] == [1, 2]


def test_broad_disease_answer_selects_details_instead_of_table_headers() -> None:
    question = "امراض الزيتون"
    passage = Passage(
        "التدخل األساسي العالمات الواضحة في السانية وقت الظهور المرض /اآلفة. "
        "مرض عين الطاووس مرض فطري منتشر في الزيتون. تظهر بقع دائرية على الورقة.",
        "guide.pdf",
        2,
    )
    intent = detect_intent(question)
    result = grounded_answer(
        question,
        [(passage, 0.8)],
        0.4,
        retrieval_query=enrich_query(question, intent, use_arabic_hint=True),
    )

    assert "مرض فطري منتشر" in result["answer"]
    assert "التدخل األساسي" not in result["answer"]


def test_leaf_symptom_query_does_not_accept_high_score_unrelated_olive_passage() -> None:
    question = "الاوراق صفر شنوة ينجم يكون المرض"
    result = grounded_answer(
        question,
        [
            (
                Passage("المعاومة عام صابة وعام راحة في الزيتون.", "bearing.pdf", 1),
                0.9,
            ),
            (
                Passage(
                    "مرض في الزيتون وتستعمل مصايد صفراء لاصقة قرب الورق.",
                    "traps.pdf",
                    3,
                ),
                0.95,
            ),
            (
                Passage(
                    "مرجع للتعرف على أعراض الأمراض الفطرية والحشرات في الزيتون.",
                    "overview.pdf",
                    4,
                ),
                0.93,
            ),
            (
                Passage("اصفرار ورق الزيتونة سببه نقص الحديد.", "leaves.pdf", 2),
                0.7,
            ),
        ],
        0.4,
        retrieval_query=(
            "الاوراق صفر شنوة ينجم يكون المرض "
            "اصفرار ورق الزيتون أعراض أمراض أوراق الزيتونة"
        ),
    )

    assert result["refused"] is False
    assert "نقص الحديد" in result["answer"]
    assert "عام راحة" not in result["answer"]
    assert all(citation["source"] != "traps.pdf" for citation in result["citations"])
    assert all(citation["source"] != "overview.pdf" for citation in result["citations"])

    alternate_wording = grounded_answer(
        "الورق الاصفر شنوة ينجم يكون المرض",
        [
            (
                Passage(
                    "اصفرار ورق الزيتونة سببه نقص الحديد.",
                    "olive-leaves.pdf",
                    1,
                ),
                0.8,
            )
        ],
        0.4,
        retrieval_query="olive yellow leaves disease",
    )
    assert alternate_wording["refused"] is False


def test_prefers_readable_arabic_passages_over_fragmented_pdf_text() -> None:
    question = "المعاومة في الزيتون"
    fragmented = Passage(
        "الزيتون المعاومة " + " ".join(["عام"] * 28) + " ز ك م ل ف",
        "fragmented.pdf",
        1,
    )
    readable = Passage(
        "الزيتونة تعطي عام صابة ثم عام راحة، وهذه هي المعاومة.",
        "readable.pdf",
        1,
    )
    result = grounded_answer(
        question,
        [(fragmented, 0.95), (readable, 0.75)],
        0.4,
        retrieval_query=question,
    )

    assert result["refused"] is False
    assert "ز ك" not in result["answer"]
    assert [citation["source"] for citation in result["citations"]] == ["readable.pdf"]


def test_alternate_bearing_query_ignores_other_olive_topics() -> None:
    question = "شنية هية المعاومة"
    result = grounded_answer(
        question,
        [
            (
                Passage("سقي الزيتون في الصيف يحسن نمو الأشجار.", "irrigation.pdf", 1),
                0.95,
            ),
            (
                Passage(
                    "المعاومة: الزيتونة تعطي عام صابة وعام راحة.",
                    "bearing.pdf",
                    2,
                ),
                0.72,
            ),
        ],
        0.4,
        retrieval_query="olive alternate bearing alternance de production",
    )

    assert result["refused"] is False
    assert "عام صابة وعام راحة" in result["answer"]
    assert all(citation["source"] != "irrigation.pdf" for citation in result["citations"])


def test_peacock_eye_recognition_includes_visual_symptoms_from_evidence() -> None:
    question = "كيفاش نعرف مرض عين الطاووس؟"
    intent = detect_intent(question)
    passage = Passage(
        "Maladie de l'œil de paon de l'olivier. L'œil de paon est une "
        "maladie foliaire répandue en Tunisie. Elle apparaît sous forme de petites taches "
        "circulaires sur les feuilles, souvent entourées d'un halo jaune. "
        "Les feuilles malades tombent.",
        "guide.pdf",
        1,
    )
    result = grounded_answer(
        question,
        [(passage, 0.8)],
        0.42,
        retrieval_query=enrich_query(question, intent),
    )
    assert result["refused"] is False
    assert "taches circulaires" in result["answer"]
    assert "halo jaune" in result["answer"]


def test_specific_topic_answer_uses_its_best_source_without_mixing_topics() -> None:
    question = "كيفاش نعرف مرض عين الطاووس؟"
    intent = detect_intent(question)
    symptom_passage = Passage(
        "Les feuilles de l'olivier atteintes par l'œil de paon portent "
        "de petites taches circulaires entourées d'un halo jaune.",
        "symptoms.pdf",
        1,
    )
    treatment_passage = Passage(
        "Pour l'œil de paon de l'olivier, un traitement fongicide est décrit.",
        "treatment.pdf",
        2,
    )
    result = grounded_answer(
        question,
        [(symptom_passage, 0.8), (treatment_passage, 0.79)],
        0.5,
        introduction=intent.introduction,
        retrieval_query=enrich_query(question, intent),
    )
    assert result["refused"] is False
    assert "taches circulaires" in result["answer"]
    assert "traitement fongicide" not in result["answer"]
    assert [citation["source"] for citation in result["citations"]] == ["symptoms.pdf"]


def test_translates_extracted_context_when_local_translator_is_available() -> None:
    result = grounded_answer(
        "أمراض الزيتون",
        [(Passage("Les maladies de l'olivier.", "guide.pdf", 12), 0.8)],
        0.42,
        translate_to_derja=lambda text: "أمراض الزيتون",
    )
    assert "أمراض الزيتون" in result["answer"]
    assert result["citations"][0]["page"] == 12


def test_answer_prefers_query_matching_sentences_over_page_headers() -> None:
    passage = Passage(
        "The olive irrigation guide. Verticillium wilt damages olive roots.",
        "guide.pdf",
        12,
    )
    result = grounded_answer(
        "Verticillium disease in olive",
        [(passage, 0.8)],
        0.42,
        retrieval_query="olive verticillium disease",
    )
    assert "Verticillium wilt damages olive roots." in result["answer"]
    assert "irrigation guide" not in result["answer"]


def test_context_selection_uses_question_not_expanded_search_hints() -> None:
    question = "الاوراق صفر"
    passage = Passage(
        "زيت الزيتون يعطي زيتا ممتازا. الاوراق صفراء بسبب نقص الحديد.",
        "guide.pdf",
        1,
    )
    result = grounded_answer(
        question,
        [(passage, 0.8)],
        0.42,
        retrieval_query="الاوراق صفر زيت الزيتون زيت بكر ممتاز",
    )

    assert "نقص الحديد" in result["answer"]
    assert "زيتا ممتازا" not in result["answer"]


def test_context_includes_explanatory_sentences_after_a_matching_heading() -> None:
    from src.rag import _short_context

    passage = Passage(
        "Olive alternate bearing. The tree produces heavily one year and rests the next.",
        "guide.pdf",
        1,
    )
    context = _short_context(
        [(passage, 0.9)],
        12000,
        "olive alternate bearing",
    )

    assert "alternate bearing" in context
    assert "produces heavily one year" in context


def test_context_merges_overlapping_chunks_and_strips_pdf_footer() -> None:
    from src.rag import _short_context

    context = _short_context(
        [
            (
                Passage(
                    "Olive alternate bearing. A heavy crop drains tree reserves.",
                    "guide.pdf",
                    1,
                ),
                0.9,
            ),
            (
                Passage(
                    "A heavy crop drains tree reserves. The next flowering is weaker. "
                    "1 / 2 Fertinova | local guide "
                    "2 / 10 صابة غدوة تبدا اليوم – Fertinova",
                    "guide.pdf",
                    1,
                ),
                0.8,
            ),
        ],
        12000,
        "olive alternate bearing",
    )

    assert context.count("A heavy crop drains tree reserves") == 1
    assert "Fertinova" not in context
    assert "صابة غدوة" not in context


def test_context_merges_same_page_chunks_in_document_order() -> None:
    from src.rag import _merge_page_chunks

    merged = _merge_page_chunks(
        [
            Passage(
                "A heavy crop drains reserves. The next flowering is weaker.",
                "guide.pdf",
                1,
                1,
            ),
            Passage(
                "Olive alternate bearing. A heavy crop drains reserves.",
                "guide.pdf",
                1,
                0,
            ),
        ]
    )

    assert merged.index("Olive alternate bearing") < merged.index(
        "The next flowering is weaker."
    )


def test_cites_grounded_passage() -> None:
    result = grounded_answer(
        "وقتاش نقصّ الزيتون؟",
        [(Passage("contenu de l'olivier", "guide.pdf", 4), 0.8)],
        0.42,
    )
    assert result["refused"] is False
    assert result["citations"][0]["source"] == "guide.pdf"
    assert result["citations"][0]["page"] == 4
    assert "guide.pdf" not in result["answer"]
    assert "contenu" in result["answer"]


def test_keeps_grounded_answer_short() -> None:
    passage = " ".join(["الزيتون جملة مفيدة."] * 300)
    result = grounded_answer(
        "سؤال عن الزيتون",
        [(Passage(passage, "guide.pdf", 4), 0.8)],
        0.42,
    )
    assert len(result["answer"]) < 1200


def test_answer_uses_retrieved_passage_instead_of_fixed_summary() -> None:
    result = grounded_answer(
        "كيفاش نقصّ الزيتون؟",
        [(Passage("Pruning olive trees after harvest.", "guide.pdf", 4), 0.8)],
        0.42,
    )
    assert "Pruning olive trees after harvest." in result["answer"]
    assert "نحي الفروع اليابسة" not in result["answer"]


def test_redacts_pesticide_dosage() -> None:
    result = grounded_answer(
        "كيفاش نعالج عين الطاووس في الزيتون والجرعة قداش؟",
        [(Passage("Olive peacock eye treatment: use 10 ml per litre.", "guide.pdf", 4), 0.8)],
        0.42,
        introduction="باش نعطيك خلاصة على عين الطاووس:",
        dosage_sensitive=True,
    )
    assert "10 ml" not in result["answer"]
    assert "جرعة ولا" in result["answer"]


def test_dosage_redaction_does_not_strip_years_before_french_words() -> None:
    result = grounded_answer(
        "كيفاش نعالج عين الطاووس والجرعة قداش؟",
        [(Passage("L'œil de paon de l'olivier : en 2014 la maladie a été décrite. Use 5 g per litre.", "guide.pdf", 4), 0.8)],
        0.42,
        introduction="باش نعطيك خلاصة على عين الطاووس:",
        dosage_sensitive=True,
    )
    assert "2014 la maladie" in result["answer"]
    assert "5 g" not in result["answer"]


def test_accepts_arabic_prefixed_olive_disease_query() -> None:
    passage = Passage(
        "Les maladies de l'olivier touchent les feuilles et les rameaux.",
        "guide.pdf",
        10,
    )
    result = grounded_answer(
        "الامراض للزيتون",
        [(passage, 0.55)],
        0.5,
        retrieval_query="الامراض للزيتون Maladie de l'olivier",
    )
    assert result["refused"] is False
    assert result["citations"][0]["page"] == 10


def test_short_context_avoids_splitting_abbreviations_and_midword_truncation() -> None:
    from src.rag import _short_context

    passage = Passage(
        "Selon Triki et al. (2008) et Colletotrichum spp. "
        + " ".join(["mot"] * 200),
        "guide.pdf",
        1,
    )
    context = _short_context([(passage, 0.9)], 12000, "Triki Colletotrichum")
    assert len(context) <= 901
    assert "Selon Triki et al. (2008) et Colletotrichum spp." in context
    if context.endswith("…"):
        assert context[:-1].endswith("mot")


def test_accepts_arabic_plant_query_without_explicit_olive_word() -> None:
    passage = Passage(
        "المنّ حشرات صغيرة تمصّ عصير النبتة وتضعفها.",
        "aphids.pdf",
        1,
    )
    result = grounded_answer(
        "كيفاش نوقف المنّ؟",
        [(passage, 0.75)],
        0.5,
        retrieval_query="كيفاش نوقف المنّ؟",
    )
    assert result["refused"] is False
    assert "المنّ" in result["answer"]


def test_search_keeps_distinct_chunks_from_the_same_page() -> None:
    import numpy as np
    from src.rag import LocalIndex

    idx = object.__new__(LocalIndex)
    idx.index = None
    idx.passages = [
        Passage("olive alternate bearing title", "guide.pdf", 1),
        Passage("olive alternate bearing detailed explanation", "guide.pdf", 1),
    ]
    idx.vectors = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype="float32")

    class _FakeModel:
        @staticmethod
        def encode(_texts, normalize_embeddings=True):
            return np.asarray([[1.0, 0.0]], dtype="float32")

    idx.model = _FakeModel()
    results = idx.search("olive alternate bearing", top_k=2)

    assert len(results) == 2
    assert results[0][0].page == results[1][0].page


def test_broad_answer_includes_details_from_more_than_two_results() -> None:
    results = [
        (Passage(f"Les maladies de l'olivier. {detail}.", "guide.pdf", page), score)
        for page, detail, score in [
            (1, "Les symptômes touchent les feuilles", 0.9),
            (2, "Les taches entourées d'un halo jaune", 0.8),
            (3, "Les feuilles atteintes tombent", 0.7),
        ]
    ]
    answer = grounded_answer("أمراض الزيتون", results, 0.4)

    assert answer["refused"] is False
    assert "Les feuilles atteintes tombent" in answer["answer"]
    assert [citation["page"] for citation in answer["citations"]] == [1, 2, 3]


def test_numpy_search_fallback_aligns_semantic_scores() -> None:
    import numpy as np
    from src.rag import LocalIndex

    idx = object.__new__(LocalIndex)
    idx.index = None
    idx.passages = [
        Passage("غير مرتبط", "a.pdf", 1),
        Passage("مرض عين الطاووس في الزيتون", "b.pdf", 2),
    ]
    idx.vectors = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype="float32")

    class _FakeModel:
        @staticmethod
        def encode(_texts, normalize_embeddings=True):
            return np.asarray([[1.0, 0.0]], dtype="float32")

    idx.model = _FakeModel()
    results = idx.search("عين الطاووس", top_k=2)
    assert results[0][0].source == "b.pdf"
    assert results[0][1] > results[1][1]
