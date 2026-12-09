import os
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Khall Lower Dir — Gemini AI & Regional Guide",
    page_icon="🌉",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
TXT_DATASET_PATH = BASE_DIR / "khall_lower_dir_dataset.txt"

KHALL_HIGHLIGHTS = [
    {
        "Feature": "Khall (Tehsil Khall)",
        "Category": "Administrative & Geography",
        "Details": "Major town and tehsil in District Lower Dir, Khyber Pakhtunkhwa (KPK), located along the Panjkora River on the N-45 Dir–Chitral highway.",
    },
    {
        "Feature": "Khall Bazar",
        "Category": "Commerce & Market",
        "Details": "Central commercial hub of Tehsil Khall known for local trade, Pakol caps, shawls, dry fruits, chapli kabab, qahwa khanas, and village transport.",
    },
    {
        "Feature": "Japani Pul (Japanese Bridge)",
        "Category": "Iconic Landmark & Infrastructure",
        "Details": "Famous bridge over the Panjkora River at Khall built with Japanese assistance, linking Khall Bazar and N-45 with across-river villages.",
    },
    {
        "Feature": "Panjkora River",
        "Category": "Natural Geography",
        "Details": "Scenic river flowing right beside Khall Bazar and under Japani Pul, supporting local agriculture and mountain views.",
    },
    {
        "Feature": "Culture & Language",
        "Category": "Heritage",
        "Details": "Pashto-speaking Pakhtun community famous for hospitality, Hujra traditions, walnuts, honey, and traditional cuisine.",
    },
]


def get_backend_api_key() -> str:
    """Read Gemini API key strictly from Streamlit backend secrets or environment variables."""
    try:
        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


@st.cache_data(show_spinner=False)
def read_txt_knowledge(txt_path_str: str) -> str:
    """Read knowledge directly from khall_lower_dir_dataset.txt in the same folder."""
    path = Path(txt_path_str)
    if path.exists() and path.is_file():
        return path.read_text(encoding="utf-8")
    return ""


def build_knowledge_context(raw_txt: str) -> str:
    if raw_txt.strip():
        return (
            "You are a knowledgeable local guide and assistant for Khall, District Lower Dir, "
            "Khyber Pakhtunkhwa (KPK), Pakistan. Answer user questions accurately using the dataset below "
            "(including details about Khall, Khall Bazar, and Japani Pul). You may respond in English, Urdu, "
            "or Roman Urdu depending on the user's language.\n\n"
            f"KNOWLEDGE BASE (khall_lower_dir_dataset.txt):\n{raw_txt}"
        )
    fallback_df = pd.DataFrame(KHALL_HIGHLIGHTS)
    return (
        "You are a knowledgeable local guide for Khall, District Lower Dir, KPK, Pakistan. "
        "Answer questions using the information below:\n\n"
        f"{fallback_df.to_json(orient='records', indent=2)}"
    )


def _normalize_model_id(name: str) -> str:
    return name.removeprefix("models/").strip()


def _is_text_generation_model(model_id: str) -> bool:
    excluded_tokens = ("tts", "live", "image", "imagen", "veo", "audio", "embedding", "lyria")
    lower_id = model_id.lower()
    return lower_id.startswith("gemini") and not any(tok in lower_id for tok in excluded_tokens)


@st.cache_data(ttl=3600, show_spinner=False)
def discover_gemini_models(api_key: str) -> list[str]:
    """Automatically discover available Gemini text models without manual user selection."""
    preferred_fallbacks = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]
    if not api_key:
        return preferred_fallbacks

    discovered: list[str] = []

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        for m in client.models.list():
            m_id = _normalize_model_id(getattr(m, "name", "") or "")
            if not _is_text_generation_model(m_id):
                continue
            supported = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            supported_str = [str(a).lower() for a in supported]
            if not supported_str or any(k in a for a in supported_str for k in ("generate", "content")):
                if m_id not in discovered:
                    discovered.append(m_id)
    except Exception:
        pass

    ordered = [m for m in preferred_fallbacks if m in discovered] + [
        m for m in discovered if m not in preferred_fallbacks
    ]
    return ordered if ordered else preferred_fallbacks


def ask_gemini_auto_model(api_key: str, knowledge_context: str, user_question: str) -> tuple[str, str]:
    """Try available Gemini models automatically until one succeeds."""
    if not api_key:
        return (
            "⚠️ Backend `GEMINI_API_KEY` is not set. Add `GEMINI_API_KEY` in Streamlit Cloud Secrets "
            "(`.streamlit/secrets.toml`) to enable live Gemini responses.",
            "none",
        )

    prompt = f"{knowledge_context}\n\nUSER QUESTION: {user_question}"
    candidate_models = discover_gemini_models(api_key)
    errors: list[str] = []

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        for model_id in candidate_models:
            try:
                response = client.models.generate_content(model=model_id, contents=prompt)
                text = getattr(response, "text", None)
                if text and text.strip():
                    return text.strip(), model_id
            except Exception as exc:
                errors.append(f"{model_id}: {exc}")
    except ImportError:
        return "❌ `google-genai` is not installed. Add `google-genai` to `requirements.txt`.", "missing-sdk"

    return "❌ Could not get a response from Gemini: " + " | ".join(errors[-3:]), "auto-failed"


# ---------------------------------------------------------------------------
# Streamlit UI (Backend Secrets Only, Automatic Model Selection, Local .txt KB)
# ---------------------------------------------------------------------------
api_key = get_backend_api_key()
raw_txt = read_txt_knowledge(str(TXT_DATASET_PATH))
knowledge_context = build_knowledge_context(raw_txt)

st.title("🌉 Khall, Lower Dir (KPK) — Gemini AI & Dataset Hub")
st.caption("District Lower Dir, Khyber Pakhtunkhwa • Khall Bazar • Japani Pul (Japanese Bridge)")

if not raw_txt.strip():
    st.warning(
        f"`khall_lower_dir_dataset.txt` was not found at `{TXT_DATASET_PATH}`. "
        "Keep `khall_lower_dir_dataset.txt` in the same folder as `khall_app.py`."
    )

c1, c2, c3, c4 = st.columns(4)
c1.metric("District", "Lower Dir")
c2.metric("Province", "Khyber Pakhtunkhwa")
c3.metric("Famous Market", "Khall Bazar")
c4.metric("Iconic Bridge", "Japani Pul")

st.divider()

tab_chat, tab_overview, tab_txt = st.tabs(
    ["💬 Ask Gemini About Khall", "🏛️ Khall Bazar & Japani Pul", "📄 Dataset (.txt)"]
)

with tab_chat:
    st.subheader("Ask Anything About Khall, Khall Bazar & Japani Pul")
    if "khall_messages" not in st.session_state:
        st.session_state.khall_messages = []

    for msg in st.session_state.khall_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("model_used"):
                st.caption(f"Answered via: `{msg['model_used']}`")

    user_q = st.chat_input("Ask in English or Urdu (e.g., Khall Bazar aur Japani Pul ke baray mein batayein)...")
    if user_q:
        st.session_state.khall_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Generating response with Gemini..."):
                answer, model_used = ask_gemini_auto_model(api_key, knowledge_context, user_q)
            st.markdown(answer)
            st.caption(f"Answered via: `{model_used}`")
            st.session_state.khall_messages.append(
                {"role": "assistant", "content": answer, "model_used": model_used}
            )

with tab_overview:
    st.subheader("Key Landmarks & Highlights of Khall (Lower Dir)")
    st.dataframe(pd.DataFrame(KHALL_HIGHLIGHTS), use_container_width=True, hide_index=True)

with tab_txt:
    st.subheader("Knowledge Source (`khall_lower_dir_dataset.txt`)")
    st.text_area("Dataset Content", value=raw_txt, height=420, disabled=True)