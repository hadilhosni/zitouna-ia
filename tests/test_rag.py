from src.rag import Passage, grounded_answer


def test_refuses_when_relevance_is_low() -> None:
    result = grounded_answer("question hors corpus", [(Passage("x", "a.pdf", 1), 0.2)], 0.42)
    assert result["refused"] is True
    assert result["citations"] == []


def test_cites_grounded_passage() -> None:
    result = grounded_answer("وقتاش نقصّ الزيتون؟", [(Passage("contenu", "guide.pdf", 4), 0.8)], 0.42)
    assert result["refused"] is False
    assert result["citations"][0]["source"] == "guide.pdf"
    assert result["citations"][0]["page"] == 4
    assert "guide.pdf" not in result["answer"]
    assert "التقليم" in result["answer"]


def test_keeps_grounded_answer_short() -> None:
    passage = " ".join(["جملة مفيدة."] * 300)
    result = grounded_answer(
        "question",
        [(Passage(passage, "guide.pdf", 4), 0.8)],
        0.42,
    )
    assert len(result["answer"]) < 1200


def test_answer_is_tunisian_arabic_summary() -> None:
    result = grounded_answer(
        "وقتاش نقصّ الزيتون؟",
        [(Passage("texte français sur la taille", "guide.pdf", 4), 0.8)],
        0.42,
    )
    assert "التقليم" in result["answer"]
    assert "bouture" not in result["answer"].lower()
    assert "guide.pdf" not in result["answer"]


def test_redacts_pesticide_dosage() -> None:
    result = grounded_answer(
        "كيفاش نعالج عين الطاووس والجرعة قداش؟", [(Passage("استعمل 10 ml لكل لتر.", "guide.pdf", 4), 0.8)],
        0.42, dosage_sensitive=True
    )
    assert "10 ml" not in result["answer"]
    assert "جرعة ولا" in result["answer"]
