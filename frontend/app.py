"""Streamlit chat UI for the Cyber Forensic & Legal Investigation Assistant.

Talks to the FastAPI backend over HTTP and renders the rich pipeline response:
routing decision, cache hit/miss, SQL + result tables, generated charts, and the
retrieved legal sources.
"""

from __future__ import annotations

import base64
import os
import uuid

import requests
import streamlit as st

# --------------------------------------------------------------------------- config
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
API_PREFIX = os.getenv("API_PREFIX", "/api/v1")
API_BASE = f"{BACKEND_URL}{API_PREFIX}"
REQUEST_TIMEOUT = 180

AGENT_LABELS = {
    "legal_rag": ("⚖️ Legal RAG", "Pertanyaan hukum / teoretis (UU ITE)"),
    "forensic_sql": ("🗄️ Forensic SQL", "Query kuantitatif atas log forensik"),
    "data_analytics": ("📊 Data Analytics", "Visualisasi data forensik"),
}

st.set_page_config(
    page_title="Cyber Forensic & Legal Assistant",
    page_icon="🕵️",
    layout="wide",
)


# --------------------------------------------------------------------------- helpers
def _api_get(path: str) -> dict | None:
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.sidebar.error(f"Backend tidak terjangkau: {exc}")
        return None


def _post_chat(message: str, session_id: str) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            json={"message": message, "session_id": session_id},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Gagal memproses permintaan: {exc}")
        return None


def _render_debug(payload: dict) -> None:
    """Render the pipeline transparency panel for an assistant turn."""
    route = payload.get("route", "?")
    label, _ = AGENT_LABELS.get(route, (route, ""))
    cached = payload.get("cached", False)
    similarity = payload.get("similarity")

    cols = st.columns(4)
    cols[0].metric("Agen", label)
    cols[1].metric("Cache", "HIT ✅" if cached else "MISS ❌")
    cols[2].metric(
        "Similarity", f"{similarity:.3f}" if isinstance(similarity, (int, float)) else "—"
    )
    cols[3].metric("Latency", f"{payload.get('latency_ms', 0)} ms")

    with st.expander("🔎 Detail pipeline (normalisasi, rewrite, routing)"):
        st.markdown(f"**Cacheable:** `{payload.get('is_cacheable')}`")
        st.markdown(f"**Alasan routing:** {payload.get('routing_reason', '—')}")
        st.markdown(f"**Query asli:** {payload.get('original_query', '')}")
        st.markdown(f"**Setelah normalisasi:** {payload.get('normalized_query', '')}")
        st.markdown(f"**Setelah rewrite:** {payload.get('rewritten_query', '')}")

    # SQL + result table
    if payload.get("sql"):
        with st.expander("🧮 SQL yang dijalankan & data"):
            st.code(payload["sql"], language="sql")
            data = payload.get("data") or []
            if data:
                st.dataframe(data, use_container_width=True)
            else:
                st.info("Query tidak mengembalikan baris.")

    # Chart
    if payload.get("chart"):
        try:
            st.image(base64.b64decode(payload["chart"]), use_container_width=True)
        except Exception:  # pragma: no cover - defensive
            st.warning("Gagal menampilkan grafik.")

    # Sources
    sources = payload.get("sources") or []
    if sources:
        with st.expander(f"📚 Sumber hukum ({len(sources)})"):
            for i, src in enumerate(sources, start=1):
                st.markdown(f"**{i}. {src.get('source', 'dokumen')}**")
                st.caption(src.get("snippet", ""))


# --------------------------------------------------------------------------- state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, payload?}


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🕵️ Forensic & Legal AI")
    st.caption("Multi-Agent · Advanced RAG · Hybrid Semantic Cache")

    st.divider()
    st.subheader("Sesi")
    st.text_input("Session ID", key="session_id")
    if st.button("🧹 Bersihkan percakapan", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Status Backend")
    health = _api_get("/health")
    if health:
        st.success("Backend: online")
        st.caption(f"Gemini: {'✅' if health.get('gemini_configured') else '⚠️ belum diset'}")
        st.caption(f"LangSmith: {'✅' if health.get('langsmith_tracing') else 'off'}")
        st.caption(f"Chunk dokumen: {health.get('document_chunks', 0)}")

    st.divider()
    st.subheader("Semantic Cache")
    stats = _api_get("/cache/stats")
    if stats:
        st.metric("Records (SQLite)", stats.get("sqlite_records", 0))
        st.metric("Vectors (FAISS)", stats.get("faiss_vectors", 0))
        st.caption(
            f"Kapasitas: {stats.get('capacity')} · "
            f"Threshold: {stats.get('similarity_threshold')} · "
            f"Total hits: {stats.get('total_cache_hits', 0)}"
        )
    if st.button("🗑️ Kosongkan cache", use_container_width=True):
        try:
            requests.post(f"{API_BASE}/cache/clear", timeout=15).raise_for_status()
            st.success("Cache dikosongkan.")
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Gagal: {exc}")

    st.divider()
    st.caption("Contoh pertanyaan:")
    st.caption("• Apa ancaman pidana Pasal 27 ayat 3 UU ITE?")
    st.caption("• Berapa jumlah login_failed dengan severity critical?")
    st.caption("• Tampilkan grafik jumlah event per tipe.")


# --------------------------------------------------------------------------- main
st.title("Cyber Forensic & Legal Investigation Assistant")
st.caption(
    "Tanyakan soal hukum siber (UU ITE), telusuri log forensik, atau minta "
    "visualisasi data — sistem akan merutekan ke agen yang tepat."
)

# Replay history.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("payload"):
            _render_debug(msg["payload"])

# Input.
prompt = st.chat_input("Ketik pertanyaan Anda...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Memproses melalui multi-agent pipeline..."):
            payload = _post_chat(prompt, st.session_state.session_id)
        if payload:
            answer = payload.get("answer", "(tidak ada jawaban)")
            st.markdown(answer)
            _render_debug(payload)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "payload": payload}
            )
