from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from typing import Callable, Iterable, TypedDict


class Citation(TypedDict):
    source: str
    page: int
    score: float


class GroundedAnswer(TypedDict):
    answer: str
    refused: bool
    citations: list[Citation]
    score: float

@dataclass(frozen=True)
class Passage:
    text: str
    source: str
    page: int
    chunk_index: int = 0


def _chunks(text: str, size: int = 400, overlap: int = 60) -> Iterable[str]:
    words = re.split(r"\s+", text.strip())
    if not text.strip():
        return
    for start in range(0, len(words), size - overlap):
        chunk = " ".join(words[start:start + size])
        if chunk:
            yield chunk
        if start + size >= len(words):
            break


def _normalized_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).casefold()
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return text.translate(str.maketrans({
        "أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه",
    }))


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u0621-\u064a\u0671-\u06d3]+")
_STOP_WORDS = {
    "a", "an", "and", "are", "aux", "avec", "de", "des", "du", "en", "est",
    "for", "how", "la", "le", "les", "on", "or", "the", "to", "un", "une",
    "sont", "dans", "sur", "par", "plusieurs", "qui", "que", "pour",
    "what", "when", "where", "which", "who", "why", "with", "tree", "trees",
    "olive", "olives", "olivier", "oliveraie", "olea", "europaea",
    "الزيتون", "الزيتونه", "زيتون", "زيتونه", "للزيتون", "بالزيتون", "والزيتون", "زيتوني",
    "كيف", "كيفاش", "كيفش", "علاش", "وقتاش", "قداش",
    "شنوة", "شنوه", "شنو", "ما", "ماذا", "هل", "في", "من", "على", "عن", "الى", "إلى",
    "و", "او", "أو", "ال", "هذا", "هذه", "هذي", "هاذي", "هو", "هي",
    "اللي", "الي", "باش", "برشا", "موش", "مش", "كان", "كي", "فما", "توا", "هكا",
    "ممكن", "يكون", "تكون", "فيهم", "منو", "منها", "عليه", "عليها",
    "مرض", "المرض", "امراض", "الامراض", "داء",
}
_OLIVE_MARKER = re.compile(
    r"زيتون|زيتونه|olive|olivier|oliveraie|olea\s+europaea",
)
_AGRI_MARKER = re.compile(
    r"نبت|نبات|شجر|ورق|اوراق|بذر|بذور|معاوم|جني|زبر|سقي|سماد|تسميد|\bالمن\b|حشر|ذباب|كلسي|جفاف|بعل",
)
_DISEASE_MARKER = re.compile(
    r"مرض|أمراض|امراض|داء|maladie|disease|pathologie",
)
_CANCER_MARKER = re.compile(r"\bcancer\b|سرطان")
_ALTERNATE_BEARING_MARKER = re.compile(
    r"معاوم|تعاوم|تناوب\s+الحمل|alternate\s+bearing|alternance\s+de\s+production",
)
_LEAF_SYMPTOM_MARKER = re.compile(
    r"ورق|اوراق|صفار|اصفرار|صفر|تصفر|يصفر|feuilles?|jaun\w*|chlorose",
)
_YELLOW_LEAF_EVIDENCE = re.compile(
    r"(?:ورق|اوراق)(?:\s+\S+)?\s+(?:ال)?(?:اصفر\w*|صفر\w*|صفار|تصفر\w*|يصفر\w*)|"
    r"(?:ال)?(?:اصفر\w*|صفر\w*|صفار|تصفر\w*|يصفر\w*)(?:\s+\S+)?\s+(?:ورق|اوراق)",
)
_OLIVE_SPECIFIC_MARKER = re.compile(
    r"عين\s+الطاووس|(?:œil|oeil)\s+de\s+paon|cycloconium|peacock\s+eye|نقلم|"
    r"تقليم|نحش+ش|نزبر|تزبر|ازبر|زبر|olive\s+pruning|taille\s+(?:de\s+)?l['’]?olivier|"
    r"taille\s+de\s+formation",
)
_REFERENCE_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)]?\s*)?"
    r"(?:references bibliographiques|bibliographie|bibliography|references)\s*[:.]?$",
)


def _terms(text: str) -> list[str]:
    return [
        term for term in _TOKEN_PATTERN.findall(_normalized_text(text))
        if len(term) > 1 and term not in _STOP_WORDS
    ]


def _is_reference_page(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    if _REFERENCE_HEADING.match(_normalized_text(lines[0])):
        return True
    return bool(
        len(lines) > 1
        and lines[0].isdigit()
        and _REFERENCE_HEADING.match(_normalized_text(lines[1]))
    )


def _lexical_scores(query: str, passages: list[Passage]) -> list[float]:
    query_terms = set(_terms(query))
    if not query_terms or not passages:
        return [0.0] * len(passages)

    documents = [Counter(_terms(passage.text)) for passage in passages]
    document_frequencies = Counter(
        term for document in documents for term in document.keys()
    )
    average_length = sum(sum(doc.values()) for doc in documents) / len(documents)
    scores: list[float] = []
    for document in documents:
        length = sum(document.values())
        score = 0.0
        for term in query_terms:
            frequency = document.get(term, 0)
            if not frequency:
                continue
            inverse_frequency = math.log(
                1 + (len(documents) - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            denominator = frequency + 1.5 * (
                1 - 0.75 + 0.75 * length / max(average_length, 1)
            )
            score += inverse_frequency * frequency * 2.5 / denominator
        scores.append(score)

    highest_score = max(scores, default=0.0)
    return [score / highest_score if highest_score else 0.0 for score in scores]


def _extract_pdf_pages(pdf: Path) -> list[str]:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        result = subprocess.run(
            [pdftotext, "-layout", "-enc", "UTF-8", str(pdf), "-"],
            check=True,
            capture_output=True,
            encoding="utf-8",
        )
        pages = result.stdout.split("\f")
        if pages and not pages[-1].strip():
            pages.pop()
    else:
        from pypdf import PdfReader

        pages = [page.extract_text() or "" for page in PdfReader(str(pdf)).pages]

    return [_clean_pdf_page(page) for page in pages]


def _clean_pdf_page(page: str) -> str:
    text = "".join(
        char for char in unicodedata.normalize("NFKC", page)
        if unicodedata.category(char) != "Cf"
    )
    text = re.sub(
        r"دليل\s+مجاني[^\n]*?FERTI\s*NOVA",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text.strip()


def _term_matches(query_term: str, passage_terms: set[str]) -> bool:
    if query_term in passage_terms:
        return True
    return len(query_term) >= 7 and any(
        term.startswith(query_term[:7]) or query_term.startswith(term[:7])
        for term in passage_terms if len(term) >= 7
    )


def _is_fragmented_arabic(text: str) -> bool:
    arabic_tokens = re.findall(r"[\u0621-\u064a]+", text)
    isolated_letters = sum(len(token) == 1 for token in arabic_tokens)
    return (
        len(arabic_tokens) >= 30
        and isolated_letters >= 2
        and isolated_letters * 10 >= len(arabic_tokens)
    )


def _is_relevant_olive_passage(
    question: str,
    passage: Passage,
    introduction: str,
    retrieval_query: str,
    score: float,
) -> bool:
    normalized_question = _normalized_text(question)
    normalized_query = _normalized_text(f"{question} {retrieval_query}")
    question_mentions_olive = bool(_OLIVE_MARKER.search(normalized_query))
    implicit_leaf_question = bool(
        _LEAF_SYMPTOM_MARKER.search(normalized_question)
        and not _OLIVE_MARKER.search(normalized_question)
    )
    yellow_leaf_question = bool(
        _LEAF_SYMPTOM_MARKER.search(normalized_question)
        and _YELLOW_LEAF_EVIDENCE.search(normalized_question)
    )
    known_olive_topic = bool(
        _OLIVE_SPECIFIC_MARKER.search(normalized_query) and introduction
    )
    is_disease_question = bool(_DISEASE_MARKER.search(normalized_question))
    text = _normalized_text(passage.text)
    if implicit_leaf_question and not (
        _OLIVE_MARKER.search(text)
        or _OLIVE_MARKER.search(_normalized_text(passage.source))
    ):
        return False
    if yellow_leaf_question:
        return bool(_YELLOW_LEAF_EVIDENCE.search(text))
    if _ALTERNATE_BEARING_MARKER.search(normalized_question):
        return bool(_ALTERNATE_BEARING_MARKER.search(text))
    if _CANCER_MARKER.search(normalized_query):
        return bool(
            _OLIVE_MARKER.search(text) and _CANCER_MARKER.search(text)
        )
    if known_olive_topic:
        return bool(
            _OLIVE_SPECIFIC_MARKER.search(text)
            and (_OLIVE_MARKER.search(text) or _AGRI_MARKER.search(text))
        )
    if not question_mentions_olive:
        if not _AGRI_MARKER.search(normalized_query):
            return False
        passage_terms = set(_terms(text))
        query_terms = set(_terms(question))
        return any(_term_matches(term, passage_terms) for term in query_terms)
    if question_mentions_olive and not is_disease_question:
        return True

    if not (_OLIVE_MARKER.search(text) or _AGRI_MARKER.search(text)):
        return False
    query_terms = set(_terms(question))
    generic_terms = {
        "الزيتون", "زيتون", "زيتونه", "الزيتونه", "للزيتون", "بالزيتون",
        "والزيتون", "زيتوني", "olive", "olives",
        "olivier", "oliveraie", "olea", "europaea", "maladie", "maladies",
        "المرض", "الامراض", "مرض", "امراض", "داء",
        "ورق", "الورق", "اوراق", "الاوراق", "ورقه", "الورقه",
        "عرض", "اعراض", "الاعراض",
        "disease", "diseases", "pathologie", "pathologies",
        "symptome", "symptomes", "symptom", "symptoms",
        "agent", "agents", "pathogene", "pathogenes", "tableau",
        "principal", "principale", "principales",
        "quel", "quelle", "quels", "quelles",
        "sont",
    }
    specific_disease_terms = query_terms - generic_terms
    passage_terms = set(_terms(text))
    if question_mentions_olive and is_disease_question:
        if not specific_disease_terms:
            return True
        has_matching_symptom = any(
            _term_matches(term, passage_terms)
            for term in specific_disease_terms
        )
        if has_matching_symptom:
            return True
        return (
            score >= 0.62
            and not _LEAF_SYMPTOM_MARKER.search(normalized_question)
        )
    return any(_term_matches(term, passage_terms) for term in query_terms)


def extract_pdfs(folder: str | Path) -> list[Passage]:
    passages: list[Passage] = []
    for pdf in sorted(Path(folder).rglob("*.pdf")):
        references_started = False
        for page_number, text in enumerate(_extract_pdf_pages(pdf), start=1):
            if _is_reference_page(text):
                references_started = True
            if references_started:
                continue
            passages.extend(
                Passage(chunk, pdf.name, page_number, chunk_index)
                for chunk_index, chunk in enumerate(
                    _chunks(text, size=45, overlap=15)
                )
            )
    return passages


def _load_sentence_transformer(model_name: str):
    """Load SentenceTransformer from local path or cache before attempting network."""
    from sentence_transformers import SentenceTransformer

    local_path = Path(model_name)
    if local_path.exists():
        return SentenceTransformer(str(local_path), local_files_only=True)

    try:
        from huggingface_hub import snapshot_download

        candidates = [model_name] if "/" in model_name else [f"sentence-transformers/{model_name}", model_name]
        for repo_id in candidates:
            try:
                cached_dir = snapshot_download(repo_id, local_files_only=True)
                return SentenceTransformer(cached_dir, local_files_only=True)
            except Exception:
                continue
    except ImportError:
        pass

    return SentenceTransformer(model_name)


class LocalIndex:
    def __init__(self, index_dir: str | Path, model_name: str) -> None:
        import numpy as np

        self.index_dir = Path(index_dir)
        self.model = _load_sentence_transformer(model_name)
        records = json.loads((self.index_dir / "passages.json").read_text(encoding="utf-8"))
        self.passages = [Passage(**record) for record in records]
        self.index = None
        self.vectors = None
        faiss_path = self.index_dir / "index.faiss"
        vectors_path = self.index_dir / "vectors.npy"
        if faiss_path.is_file():
            try:
                import faiss
                self.index = faiss.read_index(str(faiss_path))
            except (ImportError, OSError, RuntimeError):
                self.index = None
        if self.index is None:
            self.vectors = np.load(vectors_path)

    @classmethod
    def build(cls, documents: str | Path, index_dir: str | Path, model_name: str) -> None:
        import numpy as np

        passages = extract_pdfs(documents)
        if not passages:
            raise ValueError("Aucun PDF exploitable dans le dossier des documents.")
        model = _load_sentence_transformer(model_name)
        vectors = model.encode([p.text for p in passages], normalize_embeddings=True)
        vectors = np.asarray(vectors, dtype="float32")
        output = Path(index_dir)
        output.mkdir(parents=True, exist_ok=True)
        np.save(output / "vectors.npy", vectors)
        try:
            import faiss
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            faiss.write_index(index, str(output / "index.faiss"))
        except ImportError:
            pass
        (output / "passages.json").write_text(
            json.dumps([p.__dict__ for p in passages], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def search(self, query: str, top_k: int = 5) -> list[tuple[Passage, float]]:
        import numpy as np

        if not self.passages or top_k <= 0:
            return []
        vector = self.model.encode([query], normalize_embeddings=True)
        vector = np.asarray(vector, dtype="float32")
        if self.index is not None:
            semantic_scores, passage_ids = self.index.search(vector, len(self.passages))
            semantic_scores = semantic_scores[0]
            passage_ids = passage_ids[0]
        else:
            all_scores = np.asarray(self.vectors @ vector[0])
            passage_ids = np.argsort(all_scores)[::-1]
            semantic_scores = all_scores[passage_ids]

        lexical_scores = _lexical_scores(query, self.passages)
        ranked = sorted(
            (
                (
                    int(passage_id),
                    0.45 * float(semantic_scores[rank])
                    + 0.55 * lexical_scores[int(passage_id)],
                )
                for rank, passage_id in enumerate(passage_ids)
                if 0 <= passage_id < len(self.passages)
            ),
            key=lambda match: match[1],
            reverse=True,
        )
        matches: list[tuple[Passage, float]] = []
        page_counts: Counter[tuple[str, int]] = Counter()
        for passage_id, score in ranked:
            passage = self.passages[passage_id]
            page_id = (passage.source, passage.page)
            if page_counts[page_id] >= 2:
                continue
            matches.append((passage, score))
            page_counts[page_id] += 1
            if len(matches) >= top_k:
                break
        return matches


def grounded_answer(question: str, results: list[tuple[Passage, float]],
                    min_score: float, max_chars: int = 12000,
                    introduction: str = "", dosage_sensitive: bool = False,
                    retrieval_query: str = "",
                    translate_to_derja: Callable[[str], str] | None = None) -> GroundedAnswer:
    valid = sorted(
        ((passage, score) for passage, score in results if score >= min_score),
        key=lambda result: result[1],
        reverse=True,
    )
    score = valid[0][1] if valid else (results[0][1] if results else 0.0)
    relevant = [
        (passage, passage_score) for passage, passage_score in valid
        if not _is_fragmented_arabic(passage.text)
        and _is_relevant_olive_passage(
            question,
            passage,
            introduction,
            retrieval_query,
            passage_score,
        )
    ]
    if not relevant:
        return {
            "answer": (
                "ما لقيتش في المراجع المحلية معلومة كافية ومباشرة على سؤالك. "
                "إذا تقصد الزيتون، وضّح اسم المرض أو الأعراض، وما نحبش نخمن التشخيص."
            ),
            "refused": True,
            "citations": [],
            "score": score,
        }

    passages_by_page: dict[tuple[str, int], list[Passage]] = {}
    for passage, _ in valid:
        page_id = (passage.source, passage.page)
        passages_by_page.setdefault(page_id, []).append(passage)
    fragmented_pages = {
        page_id for page_id, passages in passages_by_page.items()
        if _is_fragmented_arabic(_merge_page_chunks(passages))
    }

    specific_topic = bool(
        _OLIVE_SPECIFIC_MARKER.search(_normalized_text(question))
    )
    page_limit = 1 if specific_topic else 4
    selected_pages: set[tuple[str, int]] = set()
    for passage, _ in relevant:
        page_id = (passage.source, passage.page)
        if page_id in fragmented_pages:
            continue
        if page_id not in selected_pages:
            if len(selected_pages) >= page_limit:
                continue
            selected_pages.add(page_id)
    answer_sources = [
        result for result in relevant
        if (result[0].source, result[0].page) in selected_pages
    ]
    context_query = question
    if _ALTERNATE_BEARING_MARKER.search(_normalized_text(question)):
        context_query = f"{question} المعاومة عام صابة عام راحة"
    elif (
        _DISEASE_MARKER.search(_normalized_text(question))
        and _OLIVE_MARKER.search(_normalized_text(question))
        and not _LEAF_SYMPTOM_MARKER.search(_normalized_text(question))
        and re.search(r"[\u0600-\u06ff]", question)
    ):
        context_query = (
            f"{question} مرض فطري آفات حشرات عين الطاووس ذبابة بقع"
        )
    context = _short_context(answer_sources, max_chars, context_query)
    if not context:
        return {
            "answer": "ما لقيتش في المراجع المحلية نصًّا واضحًا نجم نجاوبك به.",
            "refused": True,
            "citations": [],
            "score": score,
        }
    safety_notice = ""
    if dosage_sensitive:
        context = re.sub(
            r"(?i)[^.!?؟\n]*(?:\d+(?:[.,]\d+)?\s*(?:%|(?:ml|l|g|kg|mg|ppm)\b)|dosage|dose|جرعة|جرعات|غرام|كمية)[^.!?؟\n]*",
            "[détails de dosage retirés pour la sécurité]",
            context,
        )
        safety_notice = (
            "\n\nمهم: ما نعطيكش جرعة ولا منتوج كيماوي محدد. "
            "استاشر مهندس فلاحي وشوف الملصقة الرسمية قبل الاستعمال."
        )
    if translate_to_derja:
        context = translate_to_derja(context)
    citations: list[Citation] = []
    cited_pages: set[tuple[str, int]] = set()
    for passage, passage_score in answer_sources:
        page_id = (passage.source, passage.page)
        if page_id in cited_pages:
            continue
        citations.append({
            "source": passage.source,
            "page": passage.page,
            "score": passage_score,
        })
        cited_pages.add(page_id)
    lead = introduction or "حسب المراجع المحلية، هاذي أقرب معلومة لسؤالك:"
    return {
        "answer": f"{lead}\n\n{context}{safety_notice}",
        "refused": False,
        "citations": citations,
        "score": score,
    }


_SENTENCE_SPLIT = re.compile(
    r"(?<!\bal)(?<!\bspp)(?<!\bsp)(?<!\bcv)(?<!\bfig)(?<!\betc)(?<!\bpp)(?<!\bp)"
    r"(?<!\b[A-Za-z])(?<!\d)(?<=[.!?؟])\s+",
    re.IGNORECASE,
)
_ARABIC_SECTION_SPLIT = re.compile(
    r"(?=\s*(?:ثانيًا|ثالثًا|رابعًا|خامسًا|سادسًا)\s*[:：])",
)


def _split_sentences(text: str) -> list[str]:
    sentences = []
    for part in _SENTENCE_SPLIT.split(text):
        sentences.extend(
            sentence.strip()
            for sentence in _ARABIC_SECTION_SPLIT.split(part)
            if sentence.strip()
        )
    return sentences or ([text] if text else [])


def _merge_page_chunks(passages: list[Passage]) -> str:
    merged: list[str] = []
    for passage in sorted(passages, key=lambda item: item.chunk_index):
        words = passage.text.split()
        if not words:
            continue
        if not merged:
            merged = words
            continue
        if len(words) <= len(merged) and any(
            merged[start:start + len(words)] == words
            for start in range(len(merged) - len(words) + 1)
        ):
            continue
        if len(merged) <= len(words) and any(
            words[start:start + len(merged)] == merged
            for start in range(len(words) - len(merged) + 1)
        ):
            merged = words
            continue

        for overlap in range(min(len(merged), len(words)), 0, -1):
            if merged[-overlap:] == words[:overlap]:
                merged.extend(words[overlap:])
                break
            if words[-overlap:] == merged[:overlap]:
                merged = words[:-overlap] + merged
                break
        else:
            merged.extend(words)
    return " ".join(merged)


def _short_context(
    valid: list[tuple[Passage, float]],
    max_chars: int,
    query: str = "",
) -> str:
    """Keep the grounded answer readable instead of dumping whole PDF passages."""
    limit = min(max_chars, 1600)
    query_terms = set(_terms(query))
    snippets: list[str] = []
    seen_sentences: set[str] = set()
    passages_by_page: dict[tuple[str, int], list[Passage]] = {}
    for passage, _ in valid:
        page_id = (passage.source, passage.page)
        if page_id not in passages_by_page and len(passages_by_page) >= 4:
            continue
        passages_by_page.setdefault(page_id, []).append(passage)
    for passages in passages_by_page.values():
        text = re.sub(
            r"\s+",
            " ",
            _clean_pdf_page(_merge_page_chunks(passages)),
        ).strip()
        text = re.sub(
            r"\s*\d+\s*/\s*\d+\s*(?:(?:تبّع|تابع)\s*)?"
            r"(?:FERTI\s*NOVA|صابة\s+غدوة\s+تبدا\s+اليوم).*$",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"^(?:FERTI\s*NOVA)(?![A-Za-z])", "", text, flags=re.IGNORECASE)
        sentences = _split_sentences(text)
        if query_terms:
            ranked_sentences = []
            for index, sentence in enumerate(sentences):
                sentence_terms = set(_terms(sentence))
                match_count = sum(
                    _term_matches(term, sentence_terms) for term in query_terms
                )
                ranked_sentences.append((match_count, index, sentence))
            ranked_sentences.sort(key=lambda item: item[0], reverse=True)
            matched = [item for item in ranked_sentences if item[0] > 0][:2]
            selected_indices = {index for _, index, _ in matched}
            selected_indices.update(
                index + 1
                for _, index, _ in matched
                if index + 1 < len(sentences)
            )
            candidate_sentences = [
                sentences[index]
                for index in sorted(selected_indices)[:3]
            ] or sentences[:3]
        else:
            candidate_sentences = sentences[:3]
        unique_sentences = []
        for sentence in candidate_sentences:
            normalized_sentence = _normalized_text(sentence)
            if normalized_sentence not in seen_sentences:
                unique_sentences.append(sentence)
                seen_sentences.add(normalized_sentence)
        snippet = " ".join(unique_sentences).strip()
        if snippet:
            snippets.append(snippet)
    context = "\n\n".join(f"• {snippet}" for snippet in snippets)
    if len(context) <= limit:
        return context
    cut = context[:limit].rsplit(" ", 1)[0].rstrip()
    return (cut or context[:limit].rstrip()) + "…"
