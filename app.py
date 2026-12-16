"""Streamlit interface for the CORTEX knowledge assistant."""

import logging
from pathlib import Path
from typing import Any

import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

from rag_assistant import config
from rag_assistant.document_processor import discover_documents
from rag_assistant.error_guidance import get_quota_error_guidance
from rag_assistant.llm_client import get_default_model
from rag_assistant.rag_pipeline import RAGPipeline
from rag_assistant.uploads import save_uploaded_files


st.set_page_config(page_title="CORTEX | Enterprise Knowledge Engine", page_icon="🧠")
st.markdown(
    """
    <style>
    .main .block-container {
        max-width: 1120px;
        padding-top: 1.5rem;
        padding-bottom: 7rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(71, 85, 105, 0.16);
    }
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(180deg, #f8faff 0%, #f1f5fb 100%);
    }
    div[data-testid="stChatInput"] {
        border: 1px solid rgba(8, 145, 178, 0.38);
        border-radius: 14px;
    }
    .stButton > button {
        border-radius: 10px;
        border-color: rgba(71, 85, 105, 0.25);
        transition: border-color 120ms ease, transform 120ms ease;
    }
    .stButton > button:hover {
        border-color: #7c3aed;
        transform: translateY(-1px);
    }
    .stButton > button:focus-visible {
        outline: 3px solid #0891b2;
        outline-offset: 2px;
    }
    [data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid rgba(71, 85, 105, 0.16);
        padding: 0.8rem 1rem;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.image(
    str(Path(__file__).resolve().parent / "assets" / "cortex-logo.svg"),
    width=430,
)
st.subheader("Contextual Orchestration for Retrieval, Trust, Evidence & eXplanations")
st.markdown("**Your Organization's Cortex for Knowledge.**")
st.caption("Ask  ·  Retrieve  ·  Understand  ·  Generate  ·  With Trust")


def show_error(message: str, guidance: str, error: Exception) -> None:
    """Show an actionable message while keeping technical detail available."""
    quota_guidance = get_quota_error_guidance(error)
    if quota_guidance is not None:
        message, guidance = quota_guidance
    st.error(message)
    st.info(guidance)
    with st.expander("Technical details", expanded=True):
        st.code(f"{type(error).__name__}: {error}")


@st.cache_resource(show_spinner=False)
def get_pipeline(
    provider: str,
    model_name: str,
    temperature: float,
    top_k: int,
    similarity_threshold: float,
) -> RAGPipeline:
    """Cache model clients and the vector index between Streamlit reruns."""
    pipeline = RAGPipeline(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
    pipeline.load_or_build_vector_store()
    return pipeline


def rebuild_index(pipeline: RAGPipeline) -> int:
    """Rebuild the local index with visible, honest progress feedback."""
    with st.status("Updating the local knowledge index...", expanded=True) as status:
        st.write(
            "Reading local documents, generating embeddings, and saving the FAISS index."
        )
        try:
            chunk_count = pipeline.rebuild_vector_store()
        except Exception:
            status.update(
                label="Index update failed",
                state="error",
                expanded=True,
            )
            raise
        status.update(
            label=f"Knowledge index ready · {chunk_count} chunks",
            state="complete",
            expanded=False,
        )
    return chunk_count


st.session_state.setdefault("messages", [])
st.session_state.setdefault("upload_key", 0)
st.session_state.setdefault("index_pending", False)

with st.sidebar:
    document_controls = st.container()
    with st.expander("Advanced settings", expanded=False):
        provider = st.selectbox(
            "LLM provider",
            ["gemini", "openai"],
            index=0 if config.LLM_PROVIDER == "gemini" else 1,
        )
        st.caption(
            "Changing providers also changes the embedding model. The first use "
            "builds a separate FAISS index and calls that provider's embedding API."
        )
        model_name = st.text_input(
            "Chat model",
            value=get_default_model(provider),
            key=f"model_{provider}",
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(config.TEMPERATURE),
            step=0.1,
        )
        top_k = st.slider("Final context chunks", 1, 10, config.TOP_K)
        similarity_threshold = st.slider(
            "Minimum reranked relevance",
            min_value=0.0,
            max_value=1.0,
            value=float(config.SIMILARITY_THRESHOLD),
            step=0.05,
            help="Higher values reject more weakly supported questions.",
        )
    clear_conversation = st.button(
        "Clear conversation",
        use_container_width=True,
        help="Remove all messages from this browser session.",
    )

if clear_conversation:
    st.session_state["messages"] = []
    st.rerun()

try:
    with st.spinner("Loading CORTEX and the local knowledge index..."):
        pipeline = get_pipeline(
            provider,
            model_name,
            temperature,
            top_k,
            similarity_threshold,
        )
except Exception as error:
    show_error(
        "CORTEX could not load its models or knowledge index.",
        "Check the selected provider's API key in .env, verify the model name "
        "and network connection, and confirm that data/ contains a readable "
        "PDF, DOCX, or TXT file. If you switched providers, verify that the "
        "selected account allows embedding requests as well as chat requests.",
        error,
    )
    st.stop()

with document_controls:
    st.subheader("Knowledge base")
    st.session_state.setdefault("upload_key", 0)
    uploaded_files = st.file_uploader(
        "Add local PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=f"upload_{st.session_state['upload_key']}",
    )
    upload_paths: list[Path] = []
    changed_paths: list[Path] = []
    if uploaded_files:
        try:
            upload_paths, changed_paths = save_uploaded_files(
                (
                    (uploaded_file.name, uploaded_file.getvalue())
                    for uploaded_file in uploaded_files
                ),
                config.DATA_DIR / "uploads",
            )
            if changed_paths:
                st.session_state["index_pending"] = True
        except OSError as error:
            show_error(
                "The uploaded file could not be saved locally.",
                "Check that the project data/ folder is writable and that sufficient disk space is available.",
                error,
            )

    if upload_paths and st.button(
        "Remove selected uploads",
        use_container_width=True,
    ):
        st.session_state["index_pending"] = True
        st.session_state["upload_key"] += 1
        try:
            for upload_path in upload_paths:
                if upload_path.exists():
                    upload_path.unlink()
        except OSError as error:
            show_error(
                "The selected upload could not be removed.",
                "Check file permissions and retry the removal.",
                error,
            )

    if st.session_state["index_pending"]:
        try:
            chunk_count = rebuild_index(pipeline)
            st.session_state["index_pending"] = False
            if changed_paths:
                st.success(
                    f"Uploaded and indexed {len(changed_paths)} file(s) "
                    f"({chunk_count} chunks)."
                )
            elif upload_paths:
                st.success(
                    f"Selected uploads removed. Index now contains {chunk_count} chunks."
                )
        except Exception as error:
            show_error(
                "The document index could not be updated.",
                "Check that each file is readable and verify provider access and available disk space.",
                error,
            )

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask CORTEX about your documents...")
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the knowledge base..."):
                result = pipeline.ask(
                    question,
                    chat_history=st.session_state["messages"][:-1],
                )
            st.markdown(result["answer"])
            if result.get("sources"):
                with st.expander("View retrieved sources", expanded=False):
                    st.caption(f"Search query: {result.get('rewritten_query', question)}")
                    for source in result["sources"]:
                        location = source["source"]
                        if source.get("page"):
                            location += f" · page {source['page']}"
                        if source.get("section"):
                            location += f" · {source['section']}"
                        st.markdown(f"**{location}**")
                        st.write(source["preview"])
                        st.caption(f"Reranking relevance: {source['score']:.3f}")
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                }
            )
        except Exception as error:
            logger.exception("CORTEX question processing failed")
            show_error(
                "CORTEX could not answer this question.",
                "Check your provider API key and network connection, then try again. "
                "If the answer is not supported by the indexed documents, try a more specific question.",
                error,
            )
