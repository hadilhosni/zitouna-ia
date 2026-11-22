from src.domain import detect_intent, enrich_query
from src.vision import arabic_label


def test_pruning_intent_adds_fao_ciheim_hint() -> None:
    intent = detect_intent("وقتاش نحشّش زيتوني؟")
    assert intent.name == "pruning"
    assert "FAO" in enrich_query("وقتاش نحشّش زيتوني؟", intent)


def test_peacock_eye_is_dosage_sensitive() -> None:
    intent = detect_intent("كيفاش نعالج عين الطاووس والجرعة قداش؟")
    assert intent.name == "peacock_eye"
    assert intent.dosage_sensitive is True


def test_labels_are_arabic() -> None:
    assert arabic_label("Saglikli") == "سليم / صحي"
    assert arabic_label("Kus_Gozu_Mantari") == "مرض عين الطاووس"
    assert arabic_label("Pas_Akari") == "سوس الصدأ"
