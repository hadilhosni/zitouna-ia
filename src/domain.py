from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class QueryIntent:
    name: str
    retrieval_hint: str
    introduction: str
    dosage_sensitive: bool = False
    arabic_hint: str = ""


def detect_intent(question: str) -> QueryIntent:
    text = question.lower()
    leaf_issue = re.search(
        r"ورق|اوراق|أوراق|صفار|اصفرار|صفر|تصفر|يصفر|"
        r"feuilles?|jaun\w*|chlorose",
        text,
    )
    alternate_bearing = re.search(
        r"معاوم|معاومة|تناوب الحمل|alternate bearing|alternance de production",
        text,
    )
    pruning = re.search(
        r"نحشّش|نحشش|نزبر|زبر|تزبر|ازبر|نقلم|نقصّ|نقص\s+(?:ال)?زيتون|تقليم|شذب|taille|élag",
        text,
    )
    peacock_eye = re.search(
        r"عين الطاووس|عين طاووس|ku[sş] gözü|peacock eye|(?:œil|oeil)\s+de\s+paon|cycloconium",
        text,
    )
    olive = re.search(r"زيتون|زيتونه|olive|olivier|olea", text)
    disease = re.search(r"مرض|أمراض|امراض|داء|maladie|disease|pathologie", text)
    other_crop = re.search(
        r"طماطم|بندورة|tomato|tomate|بطاطا|pommes?\s+de\s+terre|potato",
        text,
    )
    dosage = re.search(r"جرعة|جرعات|دوز|dosage|dose|كمّية|كمية|ml|غرام|gramme|٪|%", text)
    if alternate_bearing:
        return QueryIntent(
            "alternate_bearing",
            "olive alternate bearing alternance de production "
            "année de récolte année de repos floraison rendement",
            "",
            bool(dosage),
            "المعاومة في الزيتون عام صابة عام راحة حمل الثمار الإزهار",
        )
    if peacock_eye:
        return QueryIntent(
            "peacock_eye",
            "olive tree œil de paon Cycloconium oleaginum peacock eye symptoms "
            "taches circulaires feuilles halo jaune chute prématurée",
            "باش نعطيك خلاصة على عين الطاووس:",
            bool(dosage),
            "عين الطاووس بقع دائرية كحلة هالة صفراء ورق يصفار يطيح",
        )
    if leaf_issue and disease and not other_crop:
        return QueryIntent(
            "olive_leaf_disease",
            "olive leaves yellowing chlorosis olive diseases leaf symptoms",
            "",
            bool(dosage),
            "اصفرار ورق الزيتون أعراض أمراض أوراق الزيتونة",
        )
    if pruning:
        return QueryIntent(
            "pruning",
            "olive tree pruning taille de formation branches charpentières",
            "هاك الخلاصة:",
            bool(dosage),
            "زبر تقليم الزيتون أغصان جديدة تهوية الشجرة",
        )
    if olive and disease:
        return QueryIntent(
            "olive_disease",
            "principales maladies de l'olivier symptômes agents pathogènes tableau",
            "",
            bool(dosage),
            "أمراض الزيتون الفطرية البكتيرية الحشرات عين الطاووس اصفرار الورق",
        )
    if olive:
        return QueryIntent(
            "olive_general",
            "olive tree Olea europaea olivier",
            "",
            bool(dosage),
            "",
        )
    return QueryIntent("general", "", "", bool(dosage), "")


def enrich_query(
    question: str,
    intent: QueryIntent,
    diagnosis: str = "",
    use_arabic_hint: bool = False,
) -> str:
    hint = intent.arabic_hint if use_arabic_hint else intent.retrieval_hint
    return " ".join(part for part in (question, hint, diagnosis) if part)


def greeting_response(question: str) -> str | None:
    text = re.sub(r"[!؟?.,،]+", "", question.lower()).strip()
    if re.fullmatch(
        r"السلام عليكم|سلام|عسلامة|اهلا|أهلا|مرحبا|مرحبتين|صباح الخير|مساء الخير|hello|bonjour",
        text,
    ):
        return "أهلا بيك! اسألني على أي موضوع يخص الزيتون، ولا ابعثلي صورة للورقة."
    return None
