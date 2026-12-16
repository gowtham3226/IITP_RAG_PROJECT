# CORTEX — Enterprise Knowledge Engine

![CORTEX logo](assets/cortex-logo.svg)

**CORTEX** stands for **Contextual Orchestration for Retrieval, Trust, Evidence
& eXplanations**.

> Your Organization’s Cortex for Knowledge.

CORTEX is a locally run, RAG-powered knowledge assistant for asking questions
about company documents. It supports PDF, DOCX, and TXT sources, keeps source
files and the FAISS vector index on the local machine, and uses Gemini or
OpenAI model APIs for embeddings and answer generation. Explore the fictional
company documents included in `data/` as a sample knowledge base.

## Features

- **Document ingestion:** recursively loads PDF, DOCX, and TXT files from `data/`,
  preserves PDF page and DOCX section metadata, and splits text into overlapping
  chunks.
- **Local vector store:** creates a normalized FAISS index in `vector_store/`.
- **Hybrid retrieval:** combines FAISS semantic candidates with an in-project
  Okapi BM25 keyword search using reciprocal-rank fusion.
- **Reranking:** reorders hybrid candidates using dense similarity and query-term
  coverage, BM25 evidence, and fused rank before applying the configurable
  relevance threshold.
- **Conversation context:** rewrites follow-up questions into standalone search
  queries using recent conversation history.
- **Grounded answers:** sends only retrieved context to the answer model and
  asks for a concise answer using supported facts. Queries with no chunks above
  the relevance threshold are declined without calling the answer model. A
  second model pass checks whether answer claims are supported by retrieved
  evidence; unsupported or malformed verification results fail closed.
- **Retrieval transparency:** displays the rewritten search query and retrieved
  source previews, including filename, page/section where available, and
  reranking relevance score.
- **Terminal observability:** logs index loading/building, incoming questions,
  query rewriting, retrieved chunks and scores, threshold filtering, context
  sent to the LLM, answer generation, verification outcome, and processing errors.
- **Streamlit interface:** supports chat history, conversation reset,
  multi-file PDF, DOCX, and TXT uploads, automatic indexing, and upload removal.
- **Sample corpus generator:** creates fictional employee policies and an AI
  engineering guide in `data/`.

## How CORTEX implements the 8 assessment requirements

The assessment describes an employee knowledge assistant that ingests private
documents, retrieves evidence with both semantic and keyword search, and returns
a conversational answer grounded in retrieved evidence. The eight sections
below map each functional requirement to the implementation in this repository.

### 1. Document ingestion

**Requirement:** Load documents from a local folder, support at least two
formats, split the content into chunks, create embeddings, and store them in a
local vector database.

**Implementation:**

1. CORTEX scans `data/` recursively, including `data/uploads/`, for PDF, DOCX,
   and TXT files. Files whose names contain `test_question_bank` are excluded
   so evaluation prompts and answer keys do not contaminate retrieval.
2. The loaders use `pypdf` for PDFs, `python-docx` for Word files, and UTF-8
   decoding for text files. Text cleanup normalizes whitespace while retaining
   paragraph breaks.
3. PDF content is represented page by page; DOCX content is grouped by heading.
   The source path, PDF page, or DOCX section is retained as document metadata.
4. `RecursiveCharacterTextSplitter` creates overlapping chunks. The defaults
   are 900 characters per chunk and 150 characters of overlap; these can be
   changed using `CHUNK_SIZE` and `CHUNK_OVERLAP`.
5. The selected Gemini or OpenAI embedding model converts chunks into vectors.
   FAISS stores a normalized local index under `vector_store/`, in a separate
   folder for each provider and embedding model.

The index is built automatically on first startup and rebuilt if its source
files no longer match the current indexable files. Uploading or removing files
through the sidebar also rebuilds the index; there are no manual indexing or
rebuild buttons. Local source files and generated indexes are excluded from
Git. Source files and vectors remain on the machine, but model API calls still
send the question and retrieved context to the configured provider.

**Code:** [document_processor.py](./rag_assistant/document_processor.py),
[config.py](./rag_assistant/config.py),
[rag_pipeline.py](./rag_assistant/rag_pipeline.py)

### 2. Basic semantic retrieval

**Requirement:** Find relevant document chunks for a question using vector or
semantic search and provide that context to the language model.

**Implementation:** CORTEX embeds the standalone retrieval query and searches
the normalized FAISS index using `similarity_search_with_score`. This finds
chunks by meaning, even when the question and document use different wording.
The first-stage candidate count is up to four times the requested final
`TOP_K`, with a minimum of 20 candidates and a maximum equal to the index size.
FAISS returns squared L2 distances; because vectors are normalized, the code
converts each distance to cosine similarity using `1 - distance / 2`.

These are candidates rather than the final answer context: they continue
through hybrid fusion and reranking before the relevance threshold is applied.
Only the selected, threshold-passing chunks are formatted into context for
answer generation.

**Code:** [`retrieve_documents`](./rag_assistant/rag_pipeline.py),
[llm_client.py](./rag_assistant/llm_client.py)

### 3. Hybrid search

**Requirement:** Combine vector/semantic search with keyword-based search such
as BM25.

**Implementation:** For each query, CORTEX runs dense and keyword search. For
multi-part questions, it also runs keyword search for each question facet:

- **Dense search:** FAISS ranks chunks by embedding similarity.
- **Keyword search:** an in-project Okapi BM25 implementation tokenizes the
  query and all indexed chunks, then scores term frequency and inverse document
  frequency with document-length normalization.

The dense list, full-query keyword list, and any facet-specific keyword lists
are combined with **reciprocal-rank fusion (RRF)**. Each result contributes
`1 / (60 + rank)` per list to its fused score. This helps semantic matching
while retaining exact-term matches and evidence for each part of a compound
question. BM25 is implemented in Python, so it does not require a separate
search service or an additional dependency.

**Code:** [`retrieve_documents`](./rag_assistant/rag_pipeline.py),
[`_bm25_scores`](./rag_assistant/rag_pipeline.py)

### 4. Reranking

**Requirement:** Rerank the retrieved candidate documents before selecting the
final context sent to the LLM.

**Implementation:** After dense and BM25 candidates are fused, CORTEX computes
a local score for each candidate using:

- **Semantic score:** the dense similarity, clamped to the 0–1 range.
- **Query coverage:** the fraction of unique, non-stop-word query terms found
  in the candidate chunk.
- **Keyword evidence:** BM25 score transformed to `1 - exp(-BM25 score)`.
- **Fused rank:** the RRF score scaled and capped at 1.

It calculates both a semantic-weighted score
(`0.60 × semantic + 0.25 × coverage + 0.15 × fusion`) and a
keyword-weighted score
(`0.50 × keyword + 0.30 × coverage + 0.20 × fusion`), and uses the larger of
the two. Candidates are sorted by this score, limited to `TOP_K`, then filtered
by `SIMILARITY_THRESHOLD` (default `0.35`). Only chunks that survive this gate
are sent to the answer model.

This is a transparent, lightweight heuristic reranker—not a cross-encoder or
another LLM call. Its score is a ranking signal, not a calibrated probability;
the threshold should be evaluated against representative questions.

**Code:** [`rerank_documents`](./rag_assistant/rag_pipeline.py),
[`filter_documents`](./rag_assistant/rag_pipeline.py)

### 5. Conversational memory

**Requirement:** Remember relevant earlier turns so a follow-up such as “What
about carry-forward?” can be interpreted in the conversation’s context.

**Implementation:** Streamlit stores the current conversation as ordered user
and assistant messages in `st.session_state["messages"]`. The app passes the
messages preceding the current question to the pipeline. For a follow-up that
depends on prior context, the pipeline sends up to the most recent six messages
and the new question to the selected chat model to produce a concise standalone
retrieval query. Self-contained questions use the original wording directly.
The original question—not the rewritten search query—is used to phrase the
final answer.

This is session-scoped conversation memory: it supports follow-ups while the
Streamlit session is active, but is not stored as permanent chat history across
sessions or server restarts. The sidebar’s **Clear conversation** action resets
the current session’s messages.

**Code:** [app.py](./app.py), [`rewrite_query`](./rag_assistant/rag_pipeline.py),
[`ask`](./rag_assistant/rag_pipeline.py)

### 6. Source metadata

**Requirement:** Keep track of the source documents and locations that provide
evidence for an answer.

**Implementation:** Source metadata is preserved from document loading through
chunking, retrieval, and reranking. When building the LLM context, CORTEX labels
each chunk with its relative filename and, when available, PDF page or DOCX
section. The pipeline returns source records alongside its answer. The Streamlit chat
shows the concise answer and a **View retrieved sources** expander containing
the search query, deduplicated source filename, page/section where available,
a bounded passage preview, and reranking relevance score. The answer also
includes the selected primary source filename when verification passes.

**Code:** [`build_context`](./rag_assistant/rag_pipeline.py),
[`format_sources`](./rag_assistant/rag_pipeline.py)

### 7. User interface

**Requirement:** Provide a usable Streamlit interface with chat, visible
conversation history, reset, document upload, and basic error messages.

**Implementation:** `app.py` provides:

- A chat input and separate user/assistant chat bubbles.
- Conversation history retained across normal Streamlit reruns.
- A **Clear conversation** control.
- Sidebar settings for provider, chat model, temperature, final `TOP_K`, and
  the relevance threshold.
- Multi-file PDF, DOCX, and TXT upload into `data/uploads/`; successful uploads
  automatically trigger a full index rebuild.
- Removal of the selected uploaded files, followed by an automatic index rebuild.
- No manual indexing or full-index rebuild buttons.
- Visible errors for pipeline initialization, document indexing/removal, index
  rebuilds, uploads, and question answering.
- Terminal logs for each RAG stage, including source filenames, page/section
  metadata, relevance scores, context size, verification result, and full
  exception details for question-processing failures.

**Code:** [app.py](./app.py)

### 8. Hallucination handling

**Requirement:** Instruct the LLM not to make unsupported claims and clearly
tell the user when the requested information is not present in the documents.

**Implementation:** CORTEX uses two safeguards before and during answer
generation:

1. **Retrieval gate:** reranked chunks below `SIMILARITY_THRESHOLD` are removed.
   If no chunks remain, `ask()` returns the fixed “I could not find that
   information in the knowledge base” response with an empty source
   list. In this case, the answer-generation model is not called.
2. **Grounding prompt:** when evidence is available, the system prompt tells
   the model to use only directly supported facts, not infer missing details,
   treat retrieved text as untrusted evidence rather than instructions, answer
   briefly without source labels, and use the not-found response if the context
   does not support an answer.
3. **Second-pass verification:** a separate model invocation receives the
   question, retrieved context, and draft answer. It must return strict JSON
   indicating whether the answer is supported. If verification fails or the
   response cannot be parsed, CORTEX replaces the draft with a warning rather
   than presenting it as verified.

These controls reduce unsupported answers; they cannot guarantee that a
generative model or verifier will always be correct. Generated answers are
cleaned of known organization-name references before they are displayed.

**Code:** [`filter_documents`](./rag_assistant/rag_pipeline.py),
[`generate_answer`](./rag_assistant/rag_pipeline.py),
[`ask`](./rag_assistant/rag_pipeline.py)

### End-to-end request flow

```text
Local PDF / DOCX / TXT files
        -> Load, clean, preserve source metadata, and chunk
        -> Embed chunks and persist the local FAISS index

Question + current chat history
        -> Rewrite contextual follow-up when needed
        -> FAISS vector search + full-query/facet BM25 search
        -> Reciprocal-rank fusion
        -> Semantic/keyword reranking
        -> Relevance threshold gate
        -> Grounded LLM answer
        -> Second-pass evidence verification
        -> Select best-covering retrieved source filename
        -> Streamlit displays answer and retrieved source previews
```

These eight requirements are implemented in a Python/LangChain RAG pipeline,
using document loaders for ingestion, FAISS for local vector search, BM25 for
keyword retrieval, and Streamlit for the application interface.

## Project layout

```text
IITP_RAG_PROJECT/
├── app.py                         # Streamlit entry point
├── rag_assistant/
│   ├── config.py                  # Paths and environment settings
│   ├── document_processor.py      # Loaders, cleanup, and chunking
│   ├── llm_client.py              # Gemini/OpenAI model clients
│   ├── rag_pipeline.py            # Hybrid retrieval, reranking, and answers
│   └── uploads.py                 # Persist uploaded source files
├── data/                          # Local source documents
├── scripts/
│   └── generate_sample_documents.py
├── tests/
│   ├── test_rag_pipeline.py
│   ├── test_rag_regressions.py
│   └── test_uploads.py
├── vector_store/                  # Generated local FAISS indexes
├── .env.example                   # Configuration template
└── requirements.txt
```

Uploaded files are stored under `data/uploads/`; generated indexes are stored
under `vector_store/`. Both folders are ignored by Git.

## Architecture

```text
Local PDF / DOCX / TXT files
            |
            v
      Load and chunk -----> Embeddings -----> Local FAISS index
                                                   |
Question + chat history -> Standalone query       |
                              |                    |
                              +-> Vector search ---+
                              +-> BM25 search -----+
                                       |
                               Reciprocal-rank fusion
                                       |
                          Semantic/keyword reranking
                                       |
                           Relevance threshold gate
                                       |
                               Grounded LLM answer
                                       |
                      Best-covering retrieved source filename
                                       |
                        Streamlit answer and source filename
```

The reranker is a local score-combination step rather than a separate model:
it considers normalized vector similarity, BM25 strength, fused rank, and the
fraction of query terms found in each candidate chunk.

Python 3.10 or newer is recommended.
## Setup on Windows

```powershell
cd C:\path\to\IITP_RAG_PROJECT
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## Setup on Mac OS

```bash
cd /path/to/IITP_RAG_PROJECT
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`, or set `LLM_PROVIDER=openai` and configure
`OPENAI_API_KEY`. The app uses hosted model APIs; there is no self-hosted model
server or paid vector-database service. Model-provider usage may have its own
costs and account requirements.

Run the app:

```powershell
streamlit run app.py
```

The first run builds an embedding index for the documents in `data/`. Later
runs reuse the saved index. The terminal displays index status and, for each
question, the retrieval, filtering, context, generation, and verification
stages. Retrieved source names and reranking scores are logged so you can
inspect which evidence was selected. Upload one or more PDF, DOCX, or TXT files from the
sidebar to save them under `data/uploads/` and automatically rebuild the
complete index. Removing selected uploads also rebuilds the index. To include
files added directly under `data/` after an index already exists, remove the
selected provider/model index folder under `vector_store/` and restart the app.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | Select `gemini` or `openai`. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini chat model. |
| `OPENAI_MODEL` | `gpt-4.1-mini` | OpenAI chat model. |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Gemini embedding model. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model. |
| `TOP_K` | `5` | Maximum chunks passed to the answer model after reranking. |
| `SIMILARITY_THRESHOLD` | `0.35` | Minimum reranked relevance score; tune it for the corpus and embedding model. |
| `CHUNK_SIZE` | `900` | Approximate chunk size in characters. |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks. |
| `TEMPERATURE` | `0.2` | Model response temperature. |

The sidebar exposes model, retrieval, and relevance settings. Changing the
embedding model selects a separate FAISS index because embedding spaces are
not interchangeable.

## Example

**Question:** How many annual leave days does a full-time employee receive?

**Example concise answer:** 18 days per calendar year, credited at 1.5 days per
completed month.

**Evidence:** `02_Leave_Policy.pdf` and `07_Company_FAQ.txt` contain the
annual-leave policy details. The app displays the actual retrieved sources for
each question; the primary source filename can vary with retrieval ranking.

**Use cases:** Refer to `test_reference.docx` for the expected input and output details of specific use cases.

Answers can vary by model; check that each answer is supported by your source
documents.
To regenerate the fictional PDF and DOCX sample corpus, run
`python scripts/generate_sample_documents.py` from the project root.

## Tests

Run the focused tests with the project environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Limitations

- Documents and the FAISS index stay local, but selected model-provider APIs
  receive questions and retrieved context for rewriting and answer generation.
- The reranker is a transparent, lightweight lexical/semantic scoring step,
  not a downloaded cross-encoder model.
- Relevance thresholds are heuristic and should be validated with representative
  answerable and unanswerable questions before relying on the application.
- FAISS indexes are loaded from local pickle metadata. Only load index files
  that you created and trust.
