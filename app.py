from __future__ import annotations

import json
import hashlib
from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image

from src.config import load_config
from src.domain import detect_intent, enrich_query
from src.rag import LocalIndex, grounded_answer


st.set_page_config(
    page_title="Zitouna IA",
    page_icon="🫒",
    layout="centered",
)
config = load_config()

st.markdown(
    """
    <style>
    :root {
        --green: #2f6b45;
        --green-dark: #1d4d32;
        --green-soft: #e8f3eb;
        --page: #101814;
        --border: #dce8df;
    }
    .stApp {
        background: var(--page);
        color: #edf7f0;
    }
    .block-container {
        max-width: 760px;
        padding: 3.25rem 1rem 2rem;
    }
    .brand {
        align-items: center;
        display: flex;
        flex-direction: column;
        gap: .35rem;
        margin-bottom: 1.2rem;
        padding-top: .5rem;
        text-align: center;
    }
    .brand-icon {
        align-items: center;
        background: var(--green);
        border-radius: 50%;
        display: flex;
        font-size: 1.8rem;
        height: 3.4rem;
        justify-content: center;
        line-height: 1;
        overflow: visible;
        width: 3.4rem;
    }
    .brand-name {
        color: #f1fff5;
        font-size: 1.5rem;
        font-weight: 800;
        line-height: 1.2;
    }
    .brand-subtitle {
        color: #d3e6d8;
        font-size: .82rem;
        line-height: 1.4;
    }
    [data-testid="stChatMessage"] {
        border: 0;
        padding: .35rem 0;
    }
    [data-testid="stChatMessage"] > div:last-child {
        border-radius: 1.15rem;
        padding: .75rem 1rem;
        color: #183525;
    }
    [data-testid="stChatMessage"] > div:last-child p {
        color: inherit;
    }
    [data-testid="stChatMessage"][data-testid="stChatMessage"] {
        background: transparent;
    }
    [data-testid="stChatMessage"]:not(:has([data-testid="chatAvatarIcon-user"])) > div:last-child {
        background: #f1f8f3;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        justify-content: flex-end;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) > div:last-child {
        background: #2f8a58;
        color: white;
    }
    .composer {
        background: white;
        border: 1px solid var(--border);
        border-radius: 1.2rem;
        box-shadow: 0 8px 24px rgba(29, 77, 50, .08);
        margin-top: 1.2rem;
        padding: .75rem;
    }
    div.stButton > button {
        background: var(--green);
        border: 0;
        border-radius: 1rem;
        color: white;
        font-weight: 700;
        min-height: 2.7rem;
    }
    div.stButton > button:hover {
        background: var(--green-dark);
        color: white;
    }
    .hint {
        color: #a9c1af;
        font-size: .8rem;
        margin: .75rem 0 0;
        text-align: center;
    }
    [data-testid="stTextInput"] input {
        background: #ffffff;
        border: 1px solid #cfe0d3;
        border-radius: 1rem;
        color: #173323;
        min-height: 2.8rem;
    }
    [data-testid="stFileUploader"] section {
        background: #f1f8f3;
        border: 1px solid #cfe0d3;
        border-radius: 1rem;
        color: #173323;
    }
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span {
        color: #315a40;
    }
    [data-testid="stAudioInput"] {
        background: #f1f8f3;
        border-radius: 1rem;
        padding: .25rem;
    }
    [data-testid="stAudioInput"] * {
        color: #315a40;
    }
    [data-testid="stAlert"] {
        border-radius: 1rem;
    }
    label {
        color: #315a40 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brand">
      <div class="brand-icon">🫒</div>
      <div>
        <div class="brand-name">Zitouna IA</div>
        <div class="brand-subtitle">مساعد الفلاح بالدارجة</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "عسلامة! أنا Zitouna IA 🌿\n"
                "اسألني على الزيتون، الأمراض، التقليم، الري والتغذية. "
                "تنجم تكتب، تسجّل صوت، ولا تبعث تصويرة."
            ),
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

index_path = Path("data/index")
has_index = (
    (index_path / "passages.json").exists()
    and ((index_path / "index.faiss").exists() or (index_path / "vectors.npy").exists())
)
model_path = Path("models/olive_cnn.pt")


@st.cache_resource
def get_index() -> LocalIndex:
    return LocalIndex("data/index", config.retrieval.model_name)


st.markdown('<div class="composer">', unsafe_allow_html=True)
question = st.text_input(
    "Message",
    placeholder="اكتب سؤالك هنا...",
    label_visibility="collapsed",
)
input_columns = st.columns([1, 1, 1.2])
with input_columns[0]:
    audio_file = st.audio_input("🎙️ صوت")
with input_columns[1]:
    image_file = st.file_uploader(
        "📷 صورة",
        type=["jpg", "jpeg", "png"],
        label_visibility="visible",
    )
with input_columns[2]:
    send = st.button("إرسال  ➤", use_container_width=True)
st.markdown(
    '<div class="hint">اسأل بالدارجة. الإجابات مبنية على المراجع المحلية.</div>',
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)

if image_file:
    st.image(Image.open(image_file), caption="الصورة المرسلة", width=220)
    image_bytes = image_file.getvalue()
    image_signature = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("processed_image_signature") != image_signature:
        st.session_state.processed_image_signature = image_signature
        st.session_state.messages.append(
            {"role": "user", "content": "📷 صورة الزيتونة"}
        )
        if not model_path.exists():
            vision_answer = "ما لقيناش موديل الفحص توّا. عاود تشحّن النموذج ثم بعث الصورة."
        else:
            from src.vision import arabic_label, predict

            label, confidence = predict(
                Image.open(image_file),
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
        st.session_state.messages.append(
            {"role": "assistant", "content": vision_answer}
        )
        st.rerun()

if send:
    typed_question = question.strip()
    if typed_question:
        question = typed_question
    elif audio_file:
        from src.asr import transcribe

        audio_path = Path("data") / "question.wav"
        audio_path.write_bytes(audio_file.getvalue())
        try:
            transcription = transcribe(audio_path)
        except (FileNotFoundError, RuntimeError) as exc:
            st.error(str(exc))
            st.stop()
        question = transcription.text
        if not transcription.accepted:
            st.error("الصوت غير واضح. عاود التسجيل أو اكتب السؤال.")
            st.stop()
    else:
        st.error("اكتب سؤالاً أو سجّل سؤالاً صوتياً.")
        st.stop()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question + ("\n\n📷 صورة مرفقة" if image_file else ""),
        }
    )

    intent = detect_intent(question)
    query = enrich_query(question, intent)
    if image_file and model_path.exists():
        from src.vision import arabic_label, predict

        label, confidence = predict(Image.open(image_file), model_path, config.vision.classes)
        query = enrich_query(question, intent, arabic_label(label))

    if not has_index:
        answer = "ما فماش مراجع مفهرسة توّا. أضف PDF ثم أعد تشغيل الفهرسة."
        response = {"answer": answer, "refused": True, "citations": [], "score": 0.0}
    else:
        results = get_index().search(query, config.retrieval.top_k)
        response = grounded_answer(
            question,
            results,
            config.retrieval.min_score,
            config.safety.max_context_chars,
            intent.introduction,
            intent.dosage_sensitive and config.safety.prohibit_pesticide_dosage,
        )

    st.session_state.messages.append(
        {"role": "assistant", "content": response["answer"]}
    )
    Path("data").mkdir(exist_ok=True)
    with Path("data/decisions.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"question": question, **response}, ensure_ascii=False) + "\n")
    st.rerun()
