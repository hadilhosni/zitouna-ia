from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentation_assistant_oleicole.pptx"

GREEN = RGBColor(35, 91, 62)
OLIVE = RGBColor(115, 128, 45)
CREAM = RGBColor(249, 247, 239)
DARK = RGBColor(40, 45, 42)
WHITE = RGBColor(255, 255, 255)


def add_background(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = CREAM
    bar = slide.shapes.add_shape(1, 0, 0, Inches(0.18), Inches(7.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = GREEN
    bar.line.fill.background()


def add_footer(slide, number: int) -> None:
    box = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(12.2), Inches(0.25))
    paragraph = box.text_frame.paragraphs[0]
    paragraph.text = f"Assistant vocal oléicole en darija | {number}"
    paragraph.font.size = Pt(9)
    paragraph.font.color.rgb = OLIVE
    paragraph.alignment = PP_ALIGN.RIGHT


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    box = slide.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(11.9), Inches(0.7))
    paragraph = box.text_frame.paragraphs[0]
    paragraph.text = title
    paragraph.font.size = Pt(28)
    paragraph.font.bold = True
    paragraph.font.color.rgb = GREEN
    if subtitle:
        sub = slide.shapes.add_textbox(Inches(0.72), Inches(1.05), Inches(11.5), Inches(0.4))
        p = sub.text_frame.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(14)
        p.font.color.rgb = OLIVE


def add_bullets(slide, items: list[str], top: float = 1.45, font_size: int = 20) -> None:
    box = slide.shapes.add_textbox(Inches(0.95), Inches(top), Inches(11.2), Inches(5.2))
    frame = box.text_frame
    frame.word_wrap = True
    frame.clear()
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"• {item}"
        paragraph.level = 0
        paragraph.font.size = Pt(font_size)
        paragraph.font.color.rgb = DARK
        paragraph.space_after = Pt(12)


def add_table(slide, headers: list[str], rows: list[list[str]]) -> None:
    table_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(0.7), Inches(1.45), Inches(11.8), Inches(4.9)
    )
    table = table_shape.table
    for col, header in enumerate(headers):
        cell = table.cell(0, col)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = GREEN
        for paragraph in cell.text_frame.paragraphs:
            paragraph.font.bold = True
            paragraph.font.color.rgb = WHITE
            paragraph.font.size = Pt(13)
    for row_index, row in enumerate(rows, start=1):
        for col, value in enumerate(row):
            cell = table.cell(row_index, col)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if row_index % 2 else RGBColor(238, 242, 231)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(11)
                paragraph.font.color.rgb = DARK


def add_slide(prs: Presentation, title: str, bullets: list[str], subtitle: str | None = None) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide)
    add_title(slide, title, subtitle)
    add_bullets(slide, bullets)
    add_footer(slide, len(prs.slides))


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide)
    title = slide.shapes.add_textbox(Inches(0.9), Inches(1.45), Inches(11.5), Inches(1.2))
    p = title.text_frame.paragraphs[0]
    p.text = "Assistant vocal oléicole\nen darija"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = GREEN
    sub = slide.shapes.add_textbox(Inches(0.95), Inches(4.0), Inches(11), Inches(1))
    p = sub.text_frame.paragraphs[0]
    p.text = "Vision + Whisper local + RAG documentaire + sécurité anti-hallucination"
    p.font.size = Pt(23)
    p.font.color.rgb = OLIVE
    add_footer(slide, 1)

    add_slide(prs, "Plan de présentation", [
        "1. Introduction",
        "2. Problématique",
        "3. Choix du sujet",
        "4. État de l’art",
        "5. Étude comparative et justification",
        "6. Partie expérimentale",
        "7. Conclusion et perspectives",
        "8. Références",
    ])
    add_slide(prs, "1. Introduction", [
        "Un chatbot multimodal destiné aux oléiculteurs tunisiens.",
        "Interaction par texte ou voix en arabe tunisien, avec photo d’une feuille.",
        "Réponse fondée uniquement sur un corpus agricole local et cité.",
        "Fonctionnement local : aucune clé API et aucun fournisseur distant.",
    ])
    add_slide(prs, "2. Problématique", [
        "Accès limité aux conseillers agricoles et difficulté de lecture de documents techniques.",
        "Les questions de terrain mélangent darija, arabe et vocabulaire agricole.",
        "Une mauvaise réponse peut provoquer une perte de récolte ou un risque sanitaire.",
        "Contraintes : hallucination interdite, citation obligatoire, confidentialité et faible coût.",
    ])
    add_slide(prs, "3. Choix du sujet — في جملة ما تطولش", [
        "Donner une première orientation agricole compréhensible, à partir d’une voix et d’une image.",
        "Associer une détection visuelle à une recherche documentaire vérifiable.",
        "Proposer un refus explicite lorsque la base ne contient pas la réponse.",
        "Le projet est utile, mesurable et adapté à une démonstration réelle sur téléphone.",
    ])
    add_slide(prs, "4. État de l’art : approches étudiées", [
        "Vision : CNN entraîné depuis zéro, transfer learning ResNet, ou modèle externe.",
        "ASR : service cloud, Whisper local multilingue, ou modèle spécialisé dialectal.",
        "Question-réponse : LLM libre, RAG avec génération, ou RAG extractif.",
        "Interface : application mobile native, PWA ou prototype Streamlit.",
        "Sécurité : prompt seul, seuil de récupération, filtrage et validation par sources.",
    ])
    add_slide(prs, "Architecture proposée", [
        "1. Photo → ResNet18 → classe et confiance.",
        "2. Voix → Whisper base local → texte, langue et qualité audio.",
        "3. Question + diagnostic → requête enrichie par intention FAO/CIHEAM/EPPO.",
        "4. Embeddings multilingues → index FAISS → passages et pages.",
        "5. Seuil de pertinence → réponse citée ou refus.",
        "6. Texte arabe → TTS local Windows SAPI si une voix arabe est installée.",
    ])
    add_slide(prs, "5. Étude comparative", [
        "Cloud API : installation simple et bonne qualité, mais coût, dépendance réseau et confidentialité faible.",
        "LLM sans RAG : conversation fluide, mais risque élevé d’hallucination agronomique.",
        "CNN sans corpus : diagnostic visuel sans explication ni source.",
        "RAG extractif local : plus contrôlable et explicable, mais dépend fortement de la qualité des PDF.",
        "Choix final : composants locaux, seuil de refus, citations et logs d’audit.",
    ])
    add_slide(prs, "Pourquoi cette solution ?", [
        "Elle respecte la contrainte 100 % locale après installation des modèles.",
        "Elle sépare perception, recherche et génération pour localiser les erreurs.",
        "Elle privilégie une réponse extractive plutôt qu’une invention plausible.",
        "Elle autorise une amélioration future par LLM local, sans modifier le garde-fou.",
    ])
    add_slide(prs, "6. Partie expérimentale — données", [
        "Dataset d’images local organisé en train / validation / test.",
        "Train : 5 011 images ; validation : 980 ; test : 970.",
        "Classes : Kus_Gozu_Mantari, Pas_Akari, Saglikli.",
        "Affichage utilisateur : مرض عين الطاووس, سوس الصدأ, سليم / صحي.",
        "Corpus PDF prévu : FAO, EPPO, CIHEAM ; indexation dès que les PDF sont ajoutés.",
    ])
    add_slide(prs, "Expérimentation — vision", [
        "Modèle : ResNet18 local, redimensionnement 224×224 et augmentation.",
        "Meilleure validation : 77,24 %.",
        "Accuracy test : 68,76 % sur 970 images.",
        "Matrice : [[311,15,74], [22,123,155], [19,18,233]].",
        "Limite principale : confusion de Pas_Akari avec Saglikli ; validation terrain nécessaire.",
    ])
    add_slide(prs, "Expérimentation — voix et sécurité", [
        "Whisper base local : checkpoint models/whisper/base.pt, exécution CPU.",
        "Analyse : langue, durée, segments, avg_logprob et no_speech_prob.",
        "Un audio faible ou silencieux est bloqué avant le RAG.",
        "Texte manuel prioritaire si un ancien enregistrement est encore présent.",
        "8 tests automatisés réussis : ASR, intentions, labels, refus et dosage.",
    ])
    add_slide(prs, "Scénarios métier", [
        "« وقتاش نحشّش زيتوني؟ » → recherche enrichie FAO/CIHEAM sur le calendrier de taille.",
        "« كيفاش نعالج عين الطاووس؟ » → recherche EPPO sur les méthodes de lutte.",
        "Dosage demandé → détails numériques supprimés + renvoi à la notice et au conseiller.",
        "Question hors corpus → refus poli, sans réponse inventée.",
    ])
    add_slide(prs, "7. Conclusion et perspectives", [
        "La preuve de concept multimodale locale est opérationnelle.",
        "Le CNN produit un diagnostic mesuré, mais pas encore un diagnostic agronomique définitif.",
        "Le garde-fou réduit le risque principal : répondre sans preuve.",
        "Perspectives : ajouter les PDF, calibrer le seuil RAG, collecter des voix derja annotées.",
        "Améliorations : photos terrain, modèle vision équilibré, voix arabe locale et benchmark latence.",
    ])
    add_slide(prs, "8. Références", [
        "PlantVillage Dataset — images de maladies végétales.",
        "OpenAI Whisper — reconnaissance vocale multilingue locale.",
        "FAO — ressources et manuels de production oléicole.",
        "EPPO Global Database — fiches maladies et méthodes de lutte.",
        "CIHEAM-IAMB Bari — publications méditerranéennes.",
        "Sentence Transformers et FAISS — embeddings et recherche vectorielle.",
    ])
    add_slide(prs, "Merci — démonstration", [
        "Question écrite ou vocale en darija.",
        "Photo d’une feuille.",
        "Classification arabe + confiance.",
        "Recherche citée ou refus sécurisé.",
        "Questions du jury.",
    ])

    prs.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
