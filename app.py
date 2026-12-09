from __future__ import annotations

import io
import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NotRequired, TypedDict

import streamlit as st
from PIL import Image

from src.audio_recorder import decode_wav_payload, record_audio
from src.config import load_config
from src.domain import detect_intent, enrich_query, greeting_response
from src.rag import Citation, GroundedAnswer, LocalIndex, grounded_answer
from src.translation import LocalTranslator


class ChatMessage(TypedDict):
    role: str
    content: str
    citations: NotRequired[list[Citation]]


st.set_page_config(
    page_title="Zitouna IA",
    page_icon="🫒",
    layout="centered",
)
config = load_config()

# ---------------------------------------------------------------------------
# Charte graphique "Olivier"
#   Feuille   #5E9B1E  vert vif (couleur principale, bulles de l'agriculteur)
#   Olivier   #2F5D1A  vert profond (en-tête, textes forts)
#   Huile     #F2B631  or de l'huile d'olive (bouton d'envoi, accents)
#   Olive     #7A8B2D  vert olive mûr (bordures, détails)
#   Terre     #5B4126  brun du tronc (texte secondaire)
#   Crème     #FBF7E6  fond de page chaud, très lisible
# Grandes polices, gros boutons, icônes, lecture de droite à gauche.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --leaf: #5E9B1E;
        --leaf-dark: #3F7A1A;
        --tree: #2F5D1A;
        --oil: #F2B631;
        --oil-dark: #D99A12;
        --olive: #7A8B2D;
        --bark: #5B4126;
        --cream: #FBF7E6;
        --sand: #F1EAC9;
        --ink: #1F2A14;
        --line: #CFE0A6;
    }

    /* ----- Base ----- */
    html, body, .stApp, [class*="css"] {
        font-family: 'Cairo', 'Tajawal', 'Segoe UI', Tahoma, sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 100% 0%, #EAF3C8 0, transparent 38%),
            radial-gradient(circle at 0% 100%, #FBEBC0 0, transparent 34%),
            var(--cream);
        color: var(--ink);
        direction: rtl;
    }
    header[data-testid="stHeader"], #MainMenu, footer { display: none !important; }
    .block-container {
        max-width: 760px;
        padding: 1rem 1rem 3rem;
    }

    /* ----- En-tête ----- */
    .brand {
        background: linear-gradient(135deg, var(--tree) 0%, var(--leaf) 100%);
        border-radius: 0 0 2rem 2rem;
        box-shadow: 0 10px 28px rgba(47, 93, 26, .28);
        margin: -1rem -1rem 1.4rem;
        overflow: hidden;
        padding: 1.6rem 1.2rem 1.5rem;
        position: relative;
        text-align: center;
    }
    .brand::before, .brand::after {
        content: "🌿";
        font-size: 4.5rem;
        opacity: .14;
        position: absolute;
    }
    .brand::before { right: .8rem; top: .2rem; transform: rotate(25deg); }
    .brand::after  { left: .8rem; bottom: -.4rem; transform: rotate(-35deg) scaleX(-1); }
    .brand-icon {
        align-items: center;
        background: #fff;
        border: 4px solid var(--oil);
        border-radius: 50%;
        box-shadow: 0 6px 16px rgba(0, 0, 0, .2);
        display: inline-flex;
        font-size: 2.2rem;
        height: 4.4rem;
        justify-content: center;
        width: 4.4rem;
    }
    .brand-name {
        color: #fff;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.2;
        margin-top: .5rem;
    }
    .brand-subtitle {
        color: #F3FBD9;
        font-size: 1.15rem;
        font-weight: 600;
        margin-top: .15rem;
    }

    /* ----- Bulles de discussion ----- */
    [data-testid="stChatMessage"] {
        background: transparent;
        border: 0;
        gap: .7rem;
        padding: .45rem 0;
    }
    [data-testid="stChatMessage"] > div:last-child {
        border-radius: 1.5rem 1.5rem .35rem 1.5rem;
        box-shadow: 0 3px 10px rgba(47, 93, 26, .10);
        font-size: 1.25rem;
        line-height: 2;
        padding: .85rem 1.2rem;
        text-align: right;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span {
        color: inherit;
        font-size: 1.25rem;
        line-height: 2;
    }
    /* Réponse de Zitouna IA */
    [data-testid="stChatMessage"]:not(:has([data-testid="chatAvatarIcon-user"])):not(:has([data-testid="stChatMessageAvatarUser"])) > div:last-child {
        background: #FFFFFF;
        border: 2px solid var(--line);
        color: var(--ink);
    }
    /* Message de l'agriculteur */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]),
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        justify-content: flex-end;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) > div:last-child,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) > div:last-child {
        background: linear-gradient(135deg, var(--leaf) 0%, var(--leaf-dark) 100%);
        border: 0;
        border-radius: 1.5rem 1.5rem 1.5rem .35rem;
        color: #fff;
    }
    /* Avatars */
    [data-testid="chatAvatarIcon-assistant"],
    [data-testid="stChatMessageAvatarAssistant"] {
        background: var(--tree);
        border: 3px solid var(--oil);
        height: 2.8rem;
        width: 2.8rem;
    }
    [data-testid="chatAvatarIcon-user"],
    [data-testid="stChatMessageAvatarUser"] {
        background: var(--oil);
        height: 2.8rem;
        width: 2.8rem;
    }

    /* ----- Mode d'emploi en 3 icônes ----- */
    .steps {
        display: grid;
        gap: .6rem;
        grid-template-columns: repeat(3, 1fr);
        margin: 1.4rem 0 .9rem;
    }
    .step {
        background: #fff;
        border: 2px solid var(--line);
        border-radius: 1.2rem;
        color: var(--tree);
        font-size: 1.05rem;
        font-weight: 700;
        line-height: 1.4;
        padding: .6rem .3rem;
        text-align: center;
    }
    .step span { display: block; font-size: 1.8rem; line-height: 1.3; }

    /* ----- Zone de saisie ----- */
    [data-testid="stTextInput"] input {
        background: var(--tree) !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 3px solid var(--olive);
        border-radius: 1.3rem;
        box-shadow: 0 4px 14px rgba(122, 139, 45, .18);
        direction: rtl;
        font-family: inherit;
        font-size: 1.3rem;
        font-weight: 600;
        min-height: 3.7rem;
        padding: .6rem 1.1rem;
        text-align: right;
    }
    [data-testid="stTextInput"] input::placeholder { color: #C9DDA0 !important; -webkit-text-fill-color: #C9DDA0 !important; opacity: 1; font-weight: 400; }
    [data-testid="stTextInput"] input:focus {
        border-color: var(--leaf);
        box-shadow: 0 0 0 4px rgba(94, 155, 30, .25);
    }
    [data-testid="InputInstructions"] { display: none !important; }

    label, label p, [data-testid="stWidgetLabel"] p {
        color: var(--tree) !important;
        font-family: inherit;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
    }

    /* Micro */
    [data-testid="stAudioInput"] {
        background: #fff;
        border: 3px solid var(--line);
        border-radius: 1.3rem;
        padding: .35rem;
    }
    [data-testid="stAudioInput"] * { color: var(--tree); }
    [data-testid="stAudioInput"] button { color: var(--leaf-dark); }

    /* Photo : le texte anglais est masqué et remplacé par du dialecte */
    [data-testid="stFileUploader"] section {
        background: #fff;
        border: 3px dashed var(--olive);
        border-radius: 1.3rem;
        justify-content: center;
        min-height: 4.2rem;
        padding: .6rem;
    }
    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploader"] section small { display: none !important; }
    [data-testid="stFileUploader"] section button {
        background: var(--sand);
        border: 0;
        border-radius: 1rem;
        color: var(--tree);
        font-size: 0;
        min-height: 3rem;
        padding: .4rem 1rem;
        width: 100%;
    }
    [data-testid="stFileUploader"] section button::after {
        content: "📷 اختار تصويرة";
        font-family: 'Cairo', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * { color: var(--tree); }

    /* ----- Bouton d'envoi ----- */
    div.stButton > button {
        background: linear-gradient(135deg, var(--oil) 0%, var(--oil-dark) 100%);
        border: 0;
        border-radius: 1.4rem;
        box-shadow: 0 8px 20px rgba(217, 154, 18, .38);
        color: #3A2A06;
        font-family: inherit;
        font-size: 1.5rem;
        font-weight: 800;
        min-height: 4rem;
        transition: transform .12s ease, box-shadow .12s ease;
    }
    div.stButton > button p { color: #3A2A06; font-size: 1.5rem; font-weight: 800; }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #FFC84A 0%, var(--oil) 100%);
        color: #3A2A06;
        transform: translateY(-2px);
    }
    div.stButton > button:active { transform: translateY(1px); }
    div.stButton > button:focus-visible { outline: 4px solid var(--tree); }

    /* ----- Barre de saisie unique : texte + micro + photo + envoi ----- */
    [data-testid="stHorizontalBlock"] {
        align-items: center !important;
        background: var(--tree);
        border: 3px solid var(--olive);
        border-radius: 2rem;
        box-shadow: 0 6px 18px rgba(122, 139, 45, .22);
        flex-wrap: nowrap !important;
        gap: .4rem !important;
        padding: .35rem .5rem;
    }
    [data-testid="stHorizontalBlock"]:focus-within {
        border-color: var(--leaf);
        box-shadow: 0 0 0 4px rgba(94, 155, 30, .25);
    }
    [data-testid="stHorizontalBlock"] > div {
        min-width: 0 !important;
    }
    [data-testid="stHorizontalBlock"] > div:first-child {
        flex: 1 1 0 !important;
        width: auto !important;
    }
    [data-testid="stHorizontalBlock"] > div:not(:first-child) {
        flex: 0 0 auto !important;
        width: auto !important;
    }
    [data-testid="stHorizontalBlock"] [data-baseweb="input"],
    [data-testid="stHorizontalBlock"] [data-baseweb="base-input"] {
        background: transparent !important;
        border: 0 !important;
    }
    [data-testid="stHorizontalBlock"] [data-testid="stTextInput"] input {
        background: transparent !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        caret-color: var(--oil) !important;
        border: 0 !important;
        box-shadow: none !important;
        font-size: 1.2rem;
        min-height: 3.2rem;
        padding: .4rem .6rem;
    }

    /* Boutons ronds 🎙️ et 📷 (ouvrent une petite fenêtre) */
    [data-testid="stPopover"] { width: auto !important; }
    [data-testid="stPopover"] button {
        background: var(--sand) !important;
        border: 0 !important;
        border-radius: 50% !important;
        aspect-ratio: 1;
        align-items: center;
        display: inline-flex !important;
        font-size: 1.9rem !important;
        height: 3.8rem;
        justify-content: center;
        line-height: 1;
        min-height: 3.8rem;
        min-width: 3.8rem;
        padding: 0 !important;
        width: 3.8rem;
    }
    [data-testid="stPopover"] button p {
        font-size: 2rem !important;
        line-height: 1;
        margin: 0;
    }
    [data-testid="stPopover"] button > div {
        justify-content: center;
        margin: 0 !important;
        width: 100%;
    }
    [data-testid="stPopover"] button > div > div:last-child { display: none !important; }
    [data-testid="stPopover"] button:hover { background: var(--line) !important; }
    [data-testid="stPopover"] button svg,
    [data-testid="stPopover"] button [data-testid="stIconMaterial"] { display: none !important; }
    [data-testid="stPopoverBody"] {
        background: var(--cream);
        border: 3px solid var(--line);
        border-radius: 1.4rem;
        direction: rtl;
        font-family: 'Cairo', sans-serif;
        min-width: min(22rem, 88vw);
    }

    /* Bouton d'envoi dans la barre */
    [data-testid="stHorizontalBlock"] div.stButton { width: auto; }
    [data-testid="stHorizontalBlock"] div.stButton > button {
        border-radius: 1.6rem;
        box-shadow: 0 4px 12px rgba(217, 154, 18, .35);
        font-size: 1.2rem;
        min-height: 3.2rem;
        padding: 0 1rem;
    }
    [data-testid="stHorizontalBlock"] div.stButton > button p { font-size: 1.2rem; }

    .chip {
        background: #EAF3C8;
        border-radius: 1rem;
        color: var(--tree);
        display: inline-block;
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: .7rem;
        padding: .4rem .9rem;
    }

    .hint {
        color: var(--bark);
        font-size: 1.05rem;
        font-weight: 600;
        margin: .9rem 0 0;
        text-align: center;
    }

    /* ----- Messages d'erreur / image ----- */
    [data-testid="stAlert"] {
        border-radius: 1.2rem;
        font-size: 1.15rem;
        font-weight: 600;
    }
    [data-testid="stImage"] img { border: 4px solid var(--line); border-radius: 1.2rem; }
    [data-testid="stImage"] { display: flex; justify-content: center; }
    [data-testid="stImageCaption"] { color: var(--bark); font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brand">
      <div class="brand-icon">🫒</div>
      <div class="brand-name">زيتوني</div>
      <div class="brand-subtitle">فلاحتنا أذكى مع بعضنا</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "عسلامة! أنا زيتوني🌿\n"
                "اسألني على الزيتون و أمراضو. "
                "تنجم تكتب، تسجّل صوت، ولا تبعث تصويرة."
            ),
        }
    ]

messages: list[ChatMessage] = st.session_state["messages"]
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        citations = message.get("citations", [])
        if citations:
            references = "، ".join(
                f"{item['source']}، ص. {item['page']}" for item in citations
            )
            st.caption(f"المراجع: {references}")

index_path = Path("data/index")
has_index = (
    (index_path / "passages.json").exists()
    and ((index_path / "index.faiss").exists() or (index_path / "vectors.npy").exists())
)
model_path = Path("models/olive_cnn.pt")


@st.cache_resource
def get_index() -> LocalIndex:
    return LocalIndex("data/index", config.retrieval.model_name)


@st.cache_resource
def get_translator() -> LocalTranslator:
    return LocalTranslator()


st.markdown(
    """
    <div class="steps">
      <div class="step"><span>✍️</span>اكتب سؤالك</div>
      <div class="step"><span>🎙️</span>ولا سجّل صوتك</div>
      <div class="step"><span>📷</span>ولا صوّر الورقة</div>
    </div>
    """,
    unsafe_allow_html=True,
)
audio_reset_token = st.session_state.get("audio_reset_token", 0)
bar = st.columns([5, 2, 1, 2])
with bar[0]:
    question = st.text_input(
        "Message",
        placeholder="اكتب سؤالك...",
        label_visibility="collapsed",
    )
with bar[1]:
    audio_payload = record_audio(
        key=f"voice_recorder_{audio_reset_token}",
    )
with bar[2]:
    with st.popover("📷"):
        image_file = st.file_uploader(
            "📷 ابعث تصويرة",
            type=["jpg", "jpeg", "png"],
            label_visibility="visible",
        )
with bar[3]:
    send = st.button("ابعث")
if audio_payload:
    st.markdown('<div class="chip">🎙️ التسجيل واجد ✅</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hint">اسأل بالدارجة. الجواب يجي من المراجع الفلاحية.</div>',
    unsafe_allow_html=True,
)

if image_file:
    image_bytes = image_file.getvalue()
    uploaded_image = Image.open(io.BytesIO(image_bytes))
    st.image(uploaded_image, caption="الصورة المرسلة", width=220)
    image_signature = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("processed_image_signature") != image_signature:
        st.session_state.processed_image_signature = image_signature
        messages.append(
            {"role": "user", "content": "📷 صورة الزيتونة"}
        )
        if not model_path.exists():
            vision_answer = "ما لقيناش موديل الفحص توّا. عاود تشحّن النموذج ثم بعث الصورة."
        else:
            from src.vision import arabic_label, predict

            label, confidence = predict(
                uploaded_image,
                model_path,
                config.vision.classes,
            )
            result = arabic_label(label)
            percent = round(confidence * 100)
            if confidence < config.vision.min_confidence:
                vision_answer = (
                    f"نتيجـة الفحص الأولي: غير مؤكدة ({percent}٪).\n"
                    "ابعث صورة واضحة قريبة من الورقة، ومنضوية في ضوء جيد."
                )
            elif label == "Saglikli":
                vision_answer = (
                    f"نتيجـة الفحص: الورقة تبدو سليمة ({percent}٪).\n"
                    "إذا فما أعراض جديدة، بعث صورة قريبة للأوراق والثمار."
                )
            elif label == "Kus_Gozu_Mantari":
                vision_answer = (
                    f"نتيجـة الفحص: محتمل مرض عين الطاووس ({percent}٪).\n"
                    "توزع بقع داكنة محاطة بهالة صفراء على الأوراق؟ "
                    "نحي الأوراق المريضة، حسّن تهوية الشجرة، "
                    "واستاشر مهندس فلاحي قبل استعمال أي منتوج."
                )
            elif label == "Pas_Akari":
                vision_answer = (
                    f"نتيجـة الفحص: محتمل سوس الصدأ ({percent}٪).\n"
                    "فحص وجه الورقة الخلفي، ونحي الأجزاء المصابة، "
                    "واستاشر مهندس فلاحي قبل التدخل الكيماوي."
                )
            else:
                vision_answer = f"نتيجـة الفحص: {result} ({percent}٪)."
        messages.append(
            {"role": "assistant", "content": vision_answer}
        )
        st.rerun()

if send:
    typed_question = question.strip()
    if typed_question:
        question = typed_question
    elif audio_payload:
        from src.asr import transcribe

        try:
            audio_bytes = decode_wav_payload(audio_payload)
            with TemporaryDirectory(prefix="zitouna-audio-") as temp_dir:
                audio_path = Path(temp_dir) / "question.wav"
                audio_path.write_bytes(audio_bytes)
                transcription = transcribe(audio_path)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
            st.stop()
        else:
            question = transcription.text
            if not transcription.accepted:
                st.error("الصوت غير واضح. عاود التسجيل أو اكتب السؤال.")
                st.stop()
    else:
        st.error("اكتب سؤالاً أو سجّل سؤالاً صوتياً.")
        st.stop()

    messages.append(
        {
            "role": "user",
            "content": question + ("\n\n📷 صورة مرفقة" if image_file else ""),
        }
    )

    intent = detect_intent(question)
    greeting = greeting_response(question)
    diagnosis = ""
    if image_file and model_path.exists():
        from src.vision import arabic_label, predict

        label, confidence = predict(
            Image.open(io.BytesIO(image_file.getvalue())),
            model_path,
            config.vision.classes,
        )
        if confidence >= config.vision.min_confidence and label != "Saglikli":
            diagnosis = arabic_label(label)

    if greeting:
        response: GroundedAnswer = {
            "answer": greeting,
            "refused": False,
            "citations": [],
            "score": 1.0,
        }
    elif not has_index:
        answer = "ما فماش مراجع مفهرسة توّا. أضف PDF ثم أعد تشغيل الفهرسة."
        response = {"answer": answer, "refused": True, "citations": [], "score": 0.0}
    else:
        try:
            index = get_index()
            translator = get_translator() if config.retrieval.use_translation else None
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            response = {
                "answer": str(exc),
                "refused": True,
                "citations": [],
                "score": 0.0,
            }
        else:
            if translator is not None:
                french_question = translator.to_french(question)
                retrieval_query = f"{question} {french_question}"
                translate_callback = translator.to_derja
            else:
                retrieval_query = question
                translate_callback = None
            intent = detect_intent(retrieval_query)
            query = enrich_query(
                retrieval_query,
                intent,
                diagnosis,
                use_arabic_hint=translator is None,
            )
            results = index.search(query, config.retrieval.top_k)
            response = grounded_answer(
                question,
                results,
                config.retrieval.min_score,
                config.safety.max_context_chars,
                intent.introduction,
                intent.dosage_sensitive and config.safety.prohibit_pesticide_dosage,
                retrieval_query=query,
                translate_to_derja=translate_callback,
            )

    messages.append(
        {
            "role": "assistant",
            "content": response["answer"],
            "citations": response["citations"],
        }
    )
    Path("data").mkdir(exist_ok=True)
    with Path("data/decisions.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"question": question, **response}, ensure_ascii=False) + "\n")
    if audio_payload:
        st.session_state["audio_reset_token"] = audio_reset_token + 1
    st.rerun()