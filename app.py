"""Streamlit interface for the CORTEX knowledge assistant."""

from pathlib import Path
from typing import Any

import streamlit as st

from rag_assistant import config
from rag_assistant.document_processor import discover_documents
from rag_assistant.error_guidance import get_quota_error_guidance
from rag_assistant.llm_client import get_default_model
from rag_assistant.rag_pipeline import RAGPipeline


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


def display_sources(sources: list[dict[str, Any]]) -> None:
    """Display cited source cards with location and a passage preview."""
    if not sources:
        return
    with st.expander(f"Sources used ({len(sources)})", expanded=True):
        for source in sources:
            location = source["source"]
            if source.get("page"):
                location += f" · page {source['page']}"
            if source.get("section"):
                location += f" · section {source['section']}"
            with st.container(border=True):
                st.markdown(f"**{source['source']}**")
                st.caption(
                    f"{location} · relevance {source['score']:.3f}"
                )
                if source.get("preview"):
                    st.write(source["preview"])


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


def document_inventory(
    pipeline: RAGPipeline,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare local source files with the contents and time of the FAISS index."""
    summary = pipeline.get_index_summary()
    indexed_at = summary["indexed_at"]
    chunks_by_source = summary["chunks_by_source"]
    files = discover_documents(config.DATA_DIR)
    local_sources: set[str] = set()
    rows: list[dict[str, Any]] = []

    for file_path in files:
        source = file_path.relative_to(config.DATA_DIR).as_posix()
        local_sources.add(source)
        chunk_count = chunks_by_source.get(source, 0)
        if not chunk_count:
            status = "Needs indexing"
        elif indexed_at is None:
            status = "Index time unavailable"
        elif file_path.stat().st_mtime > indexed_at.timestamp():
            status = "Changed · rebuild needed"
        else:
            status = "Indexed"
        rows.append(
            {
                "source": source,
                "status": status,
                "chunks": chunk_count,
            }
        )

    for source, chunk_count in chunks_by_source.items():
        if source not in local_sources:
            rows.append(
                {
                    "source": source,
                    "status": "Source removed · rebuild needed",
                    "chunks": chunk_count,
                }
            )

    return rows, summary


def queue_suggested_question(question: str) -> None:
    """Pass a welcome-screen prompt into the normal chat submission flow."""
    st.session_state["pending_question"] = question


st.session_state.setdefault("messages", [])
st.session_state.setdefault("upload_key", 0)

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
    st.session_state.pop("pending_question", None)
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
    uploaded_file = st.file_uploader(
        "Add a local PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt"],
        key=f"upload_{st.session_state['upload_key']}",
    )

    upload_path: Path | None = None
    if uploaded_file is not None:
        upload_dir = config.DATA_DIR / "uploads"
        upload_path = upload_dir / Path(uploaded_file.name).name
        try:
            upload_dir.mkdir(parents=True, exist_ok=True)
            uploaded_content = uploaded_file.getvalue()
            if (
                not upload_path.exists()
                or upload_path.read_bytes() != uploaded_content
            ):
                upload_path.write_bytes(uploaded_content)
            st.caption("Saved locally. Index this file to make it searchable.")

            if st.button("Index uploaded documents", use_container_width=True):
                try:
                    chunk_count = rebuild_index(pipeline)
                    st.success(f"Indexed {chunk_count} document chunks.")
                except Exception as error:
                    show_error(
                        "The document index could not be updated.",
                        "Check that the file is a readable PDF, DOCX, or UTF-8 "
                        "TXT file, then verify provider access and available disk space.",
                        error,
                    )

            if st.button("Remove selected upload", use_container_width=True):
                try:
                    if upload_path.exists():
                        upload_path.unlink()
                    chunk_count = rebuild_index(pipeline)
                    st.session_state["upload_key"] += 1
                    st.success(f"Upload removed. Index now contains {chunk_count} chunks.")
                    st.rerun()
                except Exception as error:
                    show_error(
                        "The upload could not be removed from the knowledge base.",
                        "Check file permissions, then retry the removal or rebuild the index.",
                        error,
                    )
        except OSError as error:
            show_error(
                "The uploaded file could not be saved locally.",
                "Check that the project data/ folder is writable and that sufficient disk space is available.",
                error,
            )

    if st.button("Rebuild entire index", use_container_width=True):
        try:
            chunk_count = rebuild_index(pipeline)
            st.success(f"Index rebuilt with {chunk_count} chunks.")
        except Exception as error:
            show_error(
                "The local index could not be rebuilt.",
                "Check your source files, provider API access, and available disk space.",
                error,
            )

try:
    inventory, index_summary = document_inventory(pipeline)
except Exception as error:
    show_error(
        "CORTEX could not read document-index status.",
        "Try rebuilding the index. If the problem continues, check that the local FAISS files are available.",
        error,
    )
    inventory, index_summary = [], {
        "chunk_count": 0,
        "chunks_by_source": {},
        "indexed_at": None,
    }

indexed_count = sum(row["status"] == "Indexed" for row in inventory)
pending_count = len(inventory) - indexed_count
metric_columns = st.columns(3)
metric_columns[0].metric("Local documents", len(inventory))
metric_columns[1].metric("Indexed documents", indexed_count)
metric_columns[2].metric("Indexed chunks", index_summary["chunk_count"])

if pending_count:
    st.info(
        f"{pending_count} document(s) need indexing or rebuilding before their "
        "latest contents are searchable."
    )
elif inventory:
    indexed_at = index_summary["indexed_at"]
    if indexed_at is not None:
        st.caption(
            "Knowledge base current · last indexed "
            f"{indexed_at.strftime('%Y-%m-%d %H:%M %Z')}"
        )

with st.expander("Document library and indexing status", expanded=False):
    if not inventory:
        st.info("No supported documents found in data/. Add a PDF, DOCX, or TXT file.")
    else:
        for row in inventory:
            columns = st.columns([4, 2, 1])
            columns[0].write(row["source"])
            columns[1].caption(row["status"])
            columns[2].caption(f"{row['chunks']} chunks")

if not st.session_state["messages"]:
    st.markdown("### Ask your organization’s knowledge base")
    st.write(
        "CORTEX searches your local documents, then answers with evidence and "
        "source references. Try one of these questions to get started."
    )
    suggestions = [
        "How many days of paid annual leave are provided?",
        "What are the remote-work requirements?",
        "How should an AI incident be reported?",
    ]
    prompt_columns = st.columns(len(suggestions))
    for index, (column, suggestion) in enumerate(zip(prompt_columns, suggestions)):
        column.button(
            suggestion,
            key=f"suggested-question-{index}",
            use_container_width=True,
            on_click=queue_suggested_question,
            args=(suggestion,),
        )

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message.get("rewritten_query"):
                st.caption(f"Search query: {message['rewritten_query']}")
            display_sources(message.get("sources", []))

question = st.chat_input("Ask CORTEX about your documents...")
if "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.status("Searching evidence and preparing an answer...", expanded=False) as status:
                result = pipeline.ask(
                    question,
                    chat_history=st.session_state["messages"][:-1],
                )
                status.update(
                    label="Grounded answer ready",
                    state="complete",
                    expanded=False,
                )
            st.markdown(result["answer"])
            if result["rewritten_query"] != question:
                st.caption(f"Search query: {result['rewritten_query']}")
            display_sources(result["sources"])
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "rewritten_query": (
                        result["rewritten_query"]
                        if result["rewritten_query"] != question
                        else ""
                    ),
                    "sources": result["sources"],
                }
            )
        except Exception as error:
            show_error(
                "CORTEX could not answer this question.",
                "Check your provider API key and network connection, then try again. "
                "If the answer is not supported by the indexed documents, try a more specific question.",
                error,
            )
