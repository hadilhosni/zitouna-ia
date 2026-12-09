from src.translation import (
    DERJA_LANGUAGE,
    FRENCH_LANGUAGE,
    LocalTranslator,
)


def test_arabic_question_is_translated_into_french(monkeypatch) -> None:
    translator = object.__new__(LocalTranslator)
    calls = []

    def fake_translate(text: str, source_lang: str, target_lang: str) -> str:
        calls.append((text, source_lang, target_lang))
        return "maladies de l'olivier"

    monkeypatch.setattr(translator, "translate", fake_translate)

    assert translator.to_french("امراض الزيتون") == "maladies de l'olivier"
    assert calls == [("امراض الزيتون", DERJA_LANGUAGE, FRENCH_LANGUAGE)]


def test_french_question_is_not_translated_again(monkeypatch) -> None:
    translator = object.__new__(LocalTranslator)
    monkeypatch.setattr(
        translator,
        "translate",
        lambda *_args: (_ for _ in ()).throw(AssertionError("unexpected translation")),
    )

    assert translator.to_french("Maladies de l'olivier") == "Maladies de l'olivier"


def test_derja_translation_preserves_bullets(monkeypatch) -> None:
    translator = object.__new__(LocalTranslator)
    calls = []

    def fake_translate(text: str, source_lang: str, target_lang: str) -> str:
        calls.append((source_lang, target_lang))
        return "معلومة مترجمة"

    monkeypatch.setattr(translator, "translate", fake_translate)

    result = translator.to_derja("• Les maladies de l'olivier.")

    assert result == "• معلومة مترجمة"
    assert calls == [(FRENCH_LANGUAGE, DERJA_LANGUAGE)]


def test_existing_arabic_evidence_is_not_translated(monkeypatch) -> None:
    translator = object.__new__(LocalTranslator)
    monkeypatch.setattr(
        translator,
        "translate",
        lambda *_args: (_ for _ in ()).throw(AssertionError("unexpected translation")),
    )

    assert translator.to_derja("• الزيتون يحتاج إلى ماء.") == "• الزيتون يحتاج إلى ماء."


def test_derja_translation_cleans_mixed_case_and_splits_sentences(monkeypatch) -> None:
    translator = object.__new__(LocalTranslator)
    calls = []

    def fake_translate(text: str, source_lang: str, target_lang: str) -> str:
        calls.append((text, source_lang, target_lang))
        return f"[{text}]"

    monkeypatch.setattr(translator, "translate", fake_translate)

    result = translator.to_derja("• maLadie de L’œiL de paon. Une évolution rapide…")

    assert result == "• [maladie de L’œil de paon.] [Une évolution rapide]"
    assert calls == [
        ("maladie de L’œil de paon.", FRENCH_LANGUAGE, DERJA_LANGUAGE),
        ("Une évolution rapide", FRENCH_LANGUAGE, DERJA_LANGUAGE),
    ]
