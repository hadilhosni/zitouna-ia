from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class QueryIntent:
    name: str
    retrieval_hint: str
    introduction: str
    dosage_sensitive: bool = False


def detect_intent(question: str) -> QueryIntent:
    text = question.lower()
    pruning = re.search(r"نحشّش|نحشش|نقلم|نقص|تقليم|شذب|taille|élag", text)
    peacock_eye = re.search(r"عين الطاووس|عين طاووس|ku[sş] gözü|peacock eye|cycloconium", text)
    dosage = re.search(r"جرعة|جرعات|دوز|dosage|dose|كمّية|كمية|ml|غرام|gramme|٪|%", text)
    if peacock_eye:
        return QueryIntent(
            "peacock_eye",
            "EPPO olive peacock eye Cycloconium oleaginum control management",
            "باش نعطيك خلاصة على عين الطاووس:",
            bool(dosage),
        )
    if pruning:
        return QueryIntent(
            "pruning",
            "FAO CIHEAM olive pruning timing season recommended window",
            "هاك الخلاصة:",
            bool(dosage),
        )
    return QueryIntent("general", "olive Tunisia agronomy", "", bool(dosage))


def enrich_query(question: str, intent: QueryIntent, diagnosis: str = "") -> str:
    return " ".join(part for part in (question, intent.retrieval_hint, diagnosis) if part)
