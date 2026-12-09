from __future__ import annotations

from pathlib import Path
import re


MODEL_ID = "facebook/nllb-200-distilled-600M"
MODEL_DIR = Path("models/nllb-200-distilled-600M")
DERJA_LANGUAGE = "aeb_Arab"
FRENCH_LANGUAGE = "fra_Latn"
ENGLISH_LANGUAGE = "eng_Latn"

_ARABIC_SCRIPT = re.compile(r"[\u0600-\u06ff]")
_FRENCH_MARKERS = re.compile(
    r"\b(?:le|la|les|des|du|un|une|dans|avec|pour|est|sont|olivier)\b|"
    r"[àâçéèêëîïôùûüÿœ]",
    re.IGNORECASE,
)
_ENGLISH_MARKERS = re.compile(
    r"\b(?:the|is|are|of|for|with|from|tree|disease|symptoms)\b",
    re.IGNORECASE,
)


_MIXED_CASE_WORD = re.compile(
    r"\b[a-zà-ÿœæ]+[A-ZÀ-ŸŒÆ][a-zA-Zà-ÿÀ-ŸœŒæÆ]+\b|\b[a-zà-ÿœæ]{2,}[A-ZÀ-ŸŒÆ]+\b"
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+")


def _clean_for_translation(text: str) -> str:
    cleaned = _MIXED_CASE_WORD.sub(lambda match: match.group(0).lower(), text)
    return cleaned.replace("…", "").strip()


class LocalTranslator:
    def __init__(self, model_dir: str | Path = MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"موديل الترجمة موش موجود ({self.model_dir}). حمّلو مرة واحدة بالأمر: "
                ".\\.venv312\\Scripts\\python.exe -m src.download_translator"
            )

        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            local_files_only=True,
            src_lang=DERJA_LANGUAGE,
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_dir,
            local_files_only=True,
        )
        self.model.to("cpu")
        self.model.eval()

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text.strip():
            return text
        self.tokenizer.src_lang = source_lang
        target_id = self.tokenizer.convert_tokens_to_ids(target_lang)
        if target_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Code de langue NLLB non pris en charge : {target_lang}")
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        max_new_tokens = min(512, max(128, int(encoded["input_ids"].shape[1]) * 4))
        with self._torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                forced_bos_token_id=target_id,
                max_new_tokens=max_new_tokens,
                num_beams=1,
            )
        return self.tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
        )[0].strip()

    def to_french(self, text: str) -> str:
        if not _ARABIC_SCRIPT.search(text):
            return text
        return self.translate(text, DERJA_LANGUAGE, FRENCH_LANGUAGE)

    def to_derja(self, text: str) -> str:
        translated_paragraphs = []
        for paragraph in text.split("\n\n"):
            bullet = paragraph.startswith("• ")
            body = paragraph[2:] if bullet else paragraph
            if _ARABIC_SCRIPT.search(body):
                translated = body
            else:
                cleaned = _clean_for_translation(body)
                source_lang = self._source_language(cleaned)
                sentences = [s.strip() for s in _SENTENCE_SPLIT.split(cleaned) if s.strip()]
                if not sentences:
                    translated = ""
                else:
                    translated = " ".join(
                        self.translate(sentence, source_lang, DERJA_LANGUAGE)
                        for sentence in sentences
                    ).strip()
            translated_paragraphs.append(f"• {translated}" if bullet else translated)
        return "\n\n".join(translated_paragraphs)

    @staticmethod
    def _source_language(text: str) -> str:
        french_matches = len(_FRENCH_MARKERS.findall(text))
        english_matches = len(_ENGLISH_MARKERS.findall(text))
        if english_matches > french_matches:
            return ENGLISH_LANGUAGE
        return FRENCH_LANGUAGE
