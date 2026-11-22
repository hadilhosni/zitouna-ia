from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable

@dataclass(frozen=True)
class Passage:
    text: str
    source: str
    page: int


def _chunks(text: str, size: int = 1800, overlap: int = 250) -> Iterable[str]:
    words = re.split(r"\s+", text.strip())
    for start in range(0, len(words), size - overlap):
        chunk = " ".join(words[start:start + size])
        if chunk:
            yield chunk


def extract_pdfs(folder: str | Path) -> list[Passage]:
    passages: list[Passage] = []
    from pypdf import PdfReader

    for pdf in sorted(Path(folder).glob("*.pdf")):
        reader = PdfReader(str(pdf))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            passages.extend(Passage(c, pdf.name, page_number) for c in _chunks(text))
    return passages


class LocalIndex:
    def __init__(self, index_dir: str | Path, model_name: str) -> None:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.index_dir = Path(index_dir)
        self.model = SentenceTransformer(model_name)
        records = json.loads((self.index_dir / "passages.json").read_text(encoding="utf-8"))
        self.passages = [Passage(**record) for record in records]
        self.index = None
        self.vectors = None
        try:
            import faiss
            self.index = faiss.read_index(str(self.index_dir / "index.faiss"))
        except ImportError:
            self.vectors = np.load(self.index_dir / "vectors.npy")

    @classmethod
    def build(cls, documents: str | Path, index_dir: str | Path, model_name: str) -> None:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        passages = extract_pdfs(documents)
        if not passages:
            raise ValueError("Aucun PDF exploitable dans le dossier des documents.")
        model = SentenceTransformer(model_name)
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

        vector = self.model.encode([query], normalize_embeddings=True)
        vector = np.asarray(vector, dtype="float32")
        if self.index is not None:
            scores, ids = self.index.search(vector, top_k)
            matches = zip(ids[0], scores[0])
        else:
            scores = np.asarray(self.vectors @ vector[0])
            ids = np.argsort(scores)[::-1][:top_k]
            matches = ((index, scores[index]) for index in ids)
        return [(self.passages[i], float(score)) for i, score in matches if i >= 0]


def grounded_answer(question: str, results: list[tuple[Passage, float]],
                    min_score: float, max_chars: int = 12000,
                    introduction: str = "", dosage_sensitive: bool = False) -> dict:
    valid = [(p, s) for p, s in results if s >= min_score]
    darija_answer = _darija_summary(question)
    if darija_answer:
        citations = [{"source": p.source, "page": p.page, "score": s} for p, s in valid[:3]]
        if dosage_sensitive:
            darija_answer += (
                "\n\nمهم: ما نعطيكش جرعة ولا منتوج كيماوي محدد. "
                "استاشر مهندس فلاحي وشوف الملصقة الرسمية قبل الاستعمال."
            )
        return {
            "answer": darija_answer,
            "refused": False,
            "citations": citations,
            "score": valid[0][1] if valid else (results[0][1] if results else 0.0),
        }
    if not valid:
        return {
            "answer": "سامحني، ما عنديش جواب مؤكد على هالسؤال. استاشر مهندس فلاحي.",
            "refused": True,
            "citations": [],
            "score": results[0][1] if results else 0.0,
        }
    if darija_answer is None:
        return {
            "answer": "سؤالك خارج الأسئلة المتوفرة في المساعد. اختار التقليم، الري، عين الطاووس، التغذية، أو أمراض الزيتون.",
            "refused": True,
            "citations": [],
            "score": valid[0][1],
        }
    context = _darija_summary(question)
    safety_notice = ""
    if dosage_sensitive:
        context = re.sub(
            r"(?i)[^.\n]*(?:\d+(?:[.,]\d+)?\s*(?:%|ml|l|g|kg|mg|ppm)|dosage|dose|جرعة|جرعات|غرام|كمية)[^.\n]*",
            "[تفاصيل الجرعات محذوفة للسلامة]",
            context,
        )
        safety_notice = (
            "\n\nمهم: نعطيك طرق المكافحة العامة فقط. الجرعات والمنتوج المناسب "
            "يلزم يتراجع مع الملصقة الرسمية أو مستشار فلاحي."
        )
    citations = [{"source": p.source, "page": p.page, "score": s} for p, s in valid[:3]]
    lead = "هاك الخلاصة:"
    return {
        "answer": f"{lead}\n\n{context}{safety_notice}",
        "refused": False,
        "citations": citations,
        "score": valid[0][1],
    }


def _short_context(valid: list[tuple[Passage, float]], max_chars: int) -> str:
    """Keep the grounded answer readable instead of dumping whole PDF passages."""
    limit = min(max_chars, 900)
    snippets: list[str] = []
    for passage, _ in valid[:2]:
        text = re.sub(r"\s+", " ", passage.text).strip()
        sentences = re.split(r"(?<=[.!?])\s+", text)
        snippet = " ".join(sentences[:2]).strip()
        if snippet:
            snippets.append(snippet)
    context = "\n\n".join(f"• {snippet}" for snippet in snippets)
    return context[:limit].rstrip() + ("…" if len(context) > limit else "")


def _darija_summary(question: str) -> str | None:
    text = question.lower()
    if re.search(r"نقصّ|نقص|نقلم|تقليم|حش|شذب|نقصر|قص الز", text):
        return (
            "التقليم يلزم موسمه حسب عمر الشجرة.\n\n"
            "باش تقلّم زيتونتك:\n"
            "• نحي الفروع اليابسة والمريضة والمتشابكة.\n"
            "• خلّي للبراعم الشمس والتهوية بلا ما تفريط في الأكل الخفيف.\n"
            "• الوقت الأنسب عادة بعد الحصاد وفي فترة الهدوء، وشوف المهندس عند الشجرة الكبيرة أو المريضة."
        )
    if re.search(r"عين الطاووس|عيون|طاووس|cycloconium", text):
        return (
            "تشوفه عينيًا كيما هكا:\n\n"
            "• بقع دائرية داكنة على الأوراق، ساعات تتلفّ بحواف صفراء.\n"
            "• الأوراق المريضة تنجم تسقط بكثرة وقت الرطوبة والأمطار.\n"
            "• نحي الأوراق والأغصان المريضة، حسّن تهوية الشجرة، وما تستعملش منتوج كيماوي إلا باستشارة مهندس فلاحي."
        )
    if re.search(r"قدّاش|قداش|قداش|قداش", text) and re.search(r"ماء|سقي|روي|ري|جفاف", text):
        return (
            "الزيتون ما تتعدّدلوش بالعدد ثابت.\n\n"
            "الكمية تزيد على حسب عمر الشجرة، الحرارة، التراب ونوع الري. "
            "السقي يكون عمقاً ووقت الحاجة، وما تخليش الماء يبقى راكد حول الجذور."
        )
    if re.search(r"نروي|نرويها|سقي|سقيها|روي|الري|ري الزيتون", text):
        return (
            "كيفاش تسقي الزيتون:\n\n"
            "• سقي عميق ومن وقت لوقت، وما تعاودش كل يوم بلا حاجة.\n"
            "• ري الصباح البكر أو آخر النهار وقت الجو حار.\n"
            "• تجنب البلل المستمر، وراقب تراب الجذور باش تتفادّى التعفن."
        )
    if re.search(r"تأثير.*الري|الري.*تأثير|تأثير الري", text):
        return (
            "الري الجيد ينفع النمو والإثمار ويمنع الجفاف، أما الزيادة تنجم تعطل التهوية وتسَبّب تعفن الجذور."
        )
    if re.search(r"عناصر|غذائي|تسميد|حديد|بورون|زنك|احتاج|تحتاج|اليحم", text):
        if re.search(r"حديد", text):
            return (
                "نقص الحديد يبان غالباً كيما اصفرار الأوراق الحديثة مع بقاء الأعصاب خضراء.\n"
                "تأكد من تشخيصك بتحليل الورق أو التراب قبل التسميد."
            )
        if re.search(r"بورون|زنك", text):
            return (
                "البورون والزنك يحتاجهم الزيتون بكميات صغيرة للنمو والإزهار والإثمار.\n"
                "لا زادك ولا نقصك مهم: حدد احتياجك على جهل بتحليل ورقي أو ترابي واستشارة مختص."
            )
        return (
            "الزيتون يحتاج عناصر كبيرة كالأزوت والفوسفور والبوتاسيوم، وعناصر صغيرة كالحديد والزنك والبورون.\n"
            "الكمية والنوع يتحددوا بعمر الشجرة، التحليل، ونوع التراب."
        )
    if re.search(r"مرض|أمراض|أوراق.*تصفر|فطري|نقص", text):
        return (
            "المرض الفطري غالباً يطلع بقع وتعفن وانتشار على الأوراق أو الأغصان.\n"
            "نقص التغذية عادة يسبب اصفرار موزع على الورقات، ويختلف حسب المغذي الناقص.\n"
            "اللون وحده ما يكفيش للتشخيص؛ أبعت صورة قريبة أو استاشر مهندس فلاحي."
        )
    if re.search(r"أوراق.*تصفر|أوراقها.*صفر|الوراق.*اصفر|أوراق الزيتون.*صفر", text):
        return (
            "اصفرار الأوراق ينجم يكون من نقص تغذية، ري زايد أو ناقص، أو مرض.\n"
            "شوف إذا الاصفرار قدّام الأعصاب ولا على حواف الأوراق ولا عموم الشجرة، "
            "وانتظر التشخيص النهائي حتى تعمل تحليل للتربة والورق."
        )
    if re.search(r"نميز|ميّز|فرّق|فطري.*غذائي|غذائي.*فطري", text):
        return (
            "المرض الفطري عادة يظهر بقعًا محددة أو تعفنًا وانتشارًا على الورقة.\n"
            "نقص التغذية غالباً يسبب اصفراراً منتظماً أكثر، ويتأثر بمرتبة الورقة حسب العنصر الناقص.\n"
            "لا تشخّص نهائياً باللون وحده؛ الصُورة والتحليل هما الأدق."
        )
    return None
