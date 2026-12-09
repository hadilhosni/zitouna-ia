from src.domain import detect_intent, enrich_query, greeting_response
from src.vision import arabic_label


def test_pruning_intent_adds_relevant_search_terms() -> None:
    intent = detect_intent("وقتاش نحشّش زيتوني؟")
    assert intent.name == "pruning"
    query = enrich_query("وقتاش نحشّش زيتوني؟", intent)
    assert "taille de formation" in query
    assert "olive Tunisia agronomy" not in query


def test_nutrient_deficiency_is_not_misclassified_as_pruning() -> None:
    intent = detect_intent("كيفاش نعالج نقص الحديد في الزيتون؟")
    assert intent.name == "olive_general"


def test_peacock_eye_is_dosage_sensitive() -> None:
    intent = detect_intent("كيفاش نعالج عين الطاووس والجرعة قداش؟")
    assert intent.name == "peacock_eye"
    assert intent.dosage_sensitive is True


def test_french_translation_can_identify_a_known_topic() -> None:
    assert detect_intent("Comment traiter l'œil de paon ?").name == "peacock_eye"


def test_general_olive_disease_query_is_not_limited_to_named_illnesses() -> None:
    intent = detect_intent("امراض الزيتون")
    query = enrich_query("امراض الزيتون", intent)
    assert intent.name == "olive_disease"
    assert "principales maladies de l'olivier" in query
    assert "tableau" in query


def test_alternate_bearing_query_gets_olive_search_hints() -> None:
    question = "شنية هية المعاومة"
    intent = detect_intent(question)

    assert intent.name == "alternate_bearing"
    assert "زيتون" in enrich_query(question, intent, use_arabic_hint=True)


def test_yellow_leaf_disease_query_defaults_to_olive_unless_other_crop_is_named() -> None:
    intent = detect_intent("الاوراق صفر شنوة ينجم يكون المرض")
    assert intent.name == "olive_leaf_disease"
    assert "الزيتون" in enrich_query(
        "الاوراق صفر شنوة ينجم يكون المرض",
        intent,
        use_arabic_hint=True,
    )
    assert detect_intent("طماطم أوراق صفراء ومرض").name == "general"


def test_labels_are_arabic() -> None:
    assert arabic_label("Saglikli") == "سليم / صحي"
    assert arabic_label("Kus_Gozu_Mantari") == "مرض عين الطاووس"
    assert arabic_label("Pas_Akari") == "سوس الصدأ"


def test_greeting_is_answered_without_searching_the_corpus() -> None:
    answer = greeting_response("اهلا!")
    assert answer is not None
    assert "أهلا بيك" in answer
    assert greeting_response("شنوة أمراض الزيتون؟") is None


def test_arabic_hint_mode_avoids_french_terms() -> None:
    intent = detect_intent("وقتاش نزبر الزيتون؟")
    assert intent.name == "pruning"
    query = enrich_query("وقتاش نزبر الزيتون؟", intent, use_arabic_hint=True)
    assert "زبر" in query
    assert "taille de formation" not in query
