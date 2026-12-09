import json
import os
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Khall (Lower Dir, KPK) — Gemini AI Guide",
    page_icon="🌉",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
TXT_DATASET_PATH = BASE_DIR / "khall_lower_dir_dataset.txt"

DEFAULT_KHALL_PROFILE = {
    "Place Name": "Khall (Khal)",
    "District": "Lower Dir",
    "Province": "Khyber Pakhtunkhwa (KPK), Pakistan",
    "Administrative Type": "Tehsil & Town / Locality",
    "Key Landmarks": "Khall Bazar, Japani Pul (Japan Bridge)",
    "Nearby Areas": "Timergara, Balambat, Shalfalam, Maira, Tormang",
    "Primary Language": "Pashto (Urdu for official/educational use)",
}

DEFAULT_HIGHLIGHTS = [
    {
        "Topic": "Location & Geography",
        "Details": "Located in District Lower Dir, Malakand Division, Khyber Pakhtunkhwa (KPK), Pakistan, near Timergara, Shalfalam, and Maira.",
    },
    {
        "Topic": "Khall Bazar",
        "Details": "Local commercial market serving residents of Khall and surrounding villages with everyday goods, trade, and seasonal stalls.",
    },
    {
        "Topic": "Japani Pul",
        "Details": "Prominent bridge landmark in the Khall area that links local movement around Khall Bazar and nearby settlements.",
    },
    {
        "Topic": "Culture & Language",
        "Details": "Pakhtun/Yousafzai cultural setting in Lower Dir where Pashto is widely spoken alongside Urdu.",
    },
]


def get_backend_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


@st.cache_data(show_spinner=False)
def read_txt_knowledge(txt_path_str: str) -> str:
    path = Path(txt_path_str)
    if path.exists() and path.is_file():
        return path.read_text(encoding="utf-8")
    return ""


def build_knowledge_context(raw_txt: str) -> str:
    if raw_txt.strip():
        return (
            "You are a helpful local guide for Khall in District Lower Dir, Khyber Pakhtunkhwa (KPK), Pakistan. "
            "Answer accurately in the language used by the user (English, Urdu, or Roman Urdu) based on the "
            "knowledge base below. If a detail is not in the file, say clearly that it is not listed there.\n\n"
            f"KNOWLEDGE BASE (khall_lower_dir_dataset.txt):\n{raw_txt}"
        )
    fallback = {"profile": DEFAULT_KHALL_PROFILE, "highlights": DEFAULT_HIGHLIGHTS}
    return (
        "You are a helpful local guide for Khall in District Lower Dir, Khyber Pakhtunkhwa (KPK), Pakistan. "
        "Answer accurately using ONLY the data below.\n\n"
        f"KNOWLEDGE BASE:\n{json.dumps(fallback, indent=2)}"
    )


def _normalize_model_id(name: str) -> str:
    return name.removeprefix("models/").strip()


def _is_text_generation_model(model_id: str) -> bool:
    excluded = ("tts", "live", "image", "imagen", "veo", "audio", "embedding", "lyria")
    low = model_id.lower()
    return low.startswith("gemini") and not any(tok in low for tok in excluded)


@st.cache_data(ttl=3600, show_spinner=False)
def discover_gemini_models(api_key: str) -> list[str]:
    fallbacks = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]
    if not api_key:
        return fallbacks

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

    ordered = [m for m in fallbacks if m in discovered] + [m for m in discovered if m not in fallbacks]
    return ordered if ordered else fallbacks


def ask_gemini_auto(api_key: str, context: str, question: str) -> tuple[str, str]:
    if not api_key:
        return (
            "⚠️ Backend `GEMINI_API_KEY` is not set. Add it in Streamlit Secrets or environment variables.",
            "none",
        )

    try:
        from google import genai
    except ImportError:
        return "❌ `google-genai` is not installed. Add `google-genai` to `requirements.txt`.", "missing-sdk"

    client = genai.Client(api_key=api_key)
    prompt = f"{context}\n\nUSER QUESTION: {question}"
    errors: list[str] = []

    for model_id in discover_gemini_models(api_key):
        try:
            response = client.models.generate_content(model=model_id, contents=prompt)
            text = getattr(response, "text", None)
            if text and text.strip():
                return text.strip(), model_id
        except Exception as exc:
            errors.append(f"{model_id}: {exc}")

    return "❌ Could not get a response from available Gemini models: " + " | ".join(errors[-3:]), "auto-failed"


api_key = get_backend_api_key()
raw_txt = read_txt_knowledge(str(TXT_DATASET_PATH))
context_text = build_knowledge_context(raw_txt)

st.title("🌉 Khall (Lower Dir, KPK) — Gemini AI Guide")
st.caption("Knowledge from `khall_lower_dir_dataset.txt` • Backend Secrets • Automatic Gemini Model Selection")

if not raw_txt.strip():
    st.warning(f"`khall_lower_dir_dataset.txt` not found at `{TXT_DATASET_PATH}`. Place it in the same folder.")

tab_chat, tab_txt, tab_info = st.tabs(["💬 Ask Gemini", "📄 Dataset (.txt)", "📌 Key Highlights"])

with tab_chat:
    if "khall_messages" not in st.session_state:
        st.session_state.khall_messages = []

    for m in st.session_state.khall_messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("model_used"):
                st.caption(f"Model: `{m['model_used']}`")

    user_q = st.chat_input("Ask about Khall Lower Dir, Khall Bazar, or Japani Pul...")
    if user_q:
        st.session_state.khall_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Searching Khall dataset with Gemini..."):
                reply, model_used = ask_gemini_auto(api_key, context_text, user_q)
            st.markdown(reply)
            st.caption(f"Model: `{model_used}`")
            st.session_state.khall_messages.append({"role": "assistant", "content": reply, "model_used": model_used})

with tab_txt:
    st.text_area("khall_lower_dir_dataset.txt", value=raw_txt, height=400, disabled=True)

with tab_info:
    st.dataframe(pd.DataFrame(DEFAULT_HIGHLIGHTS), use_container_width=True, hide_index=True)
