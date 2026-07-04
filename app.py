"""
Hybrid RAG PDF Chatbot
Single-file Streamlit app: app.py

Features:
- PDF upload in browser
- PDF text extraction with LangChain PyPDFLoader
- Chunking with RecursiveCharacterTextSplitter
- Dense retrieval with OpenAI embeddings + FAISS
- Sparse retrieval with BM25
- Knowledge graph with NetworkX using entity/relation triples
- Query reframing before retrieval
- k = 3 for FAISS, BM25, and graph retrieval
- API key read from OPENAI_API_KEY environment variable only

Run:
    pip install -U streamlit langchain langchain-community langchain-openai langchain-text-splitters faiss-cpu rank-bm25 networkx pypdf
    export OPENAI_API_KEY="your_key_here"
    streamlit run app.py
"""


from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Tuple

from dotenv import load_dotenv
import networkx as nx
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -----------------------------
# Load Environment Variables
# -----------------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

# -----------------------------
# Configure LangSmith Tracing
# -----------------------------
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY
os.environ["LANGCHAIN_PROJECT"] = "Hybrid-RAG"

# ----------------------------
# Configuration
# ----------------------------

K_VALUE = 3

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

# 0 means build KG for every chunk.
# For very large PDFs, set KG_MAX_CHUNKS=40 or similar to reduce cost/time.
KG_MAX_CHUNKS = int(os.getenv("KG_MAX_CHUNKS", "0"))

MAX_TRIPLES_PER_CHUNK = int(os.getenv("MAX_TRIPLES_PER_CHUNK", "6"))

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "about", "what",
    "when", "where", "which", "who", "why", "how", "are", "was", "were", "is",
    "can", "could", "would", "should", "does", "did", "has", "have", "had",
    "pdf", "document", "section", "page", "please", "tell", "explain",
}


# ----------------------------
# Utility functions
# ----------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def token_set(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_+-]{2,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def parse_json_object(text: str) -> Dict[str, Any]:
    """Parse JSON even if an LLM accidentally wraps it in prose or fences."""
    if not text:
        return {}

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return {}

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def document_label(doc: Document) -> str:
    page = doc.metadata.get("page")
    page_label = f"page {page}" if page else "page unknown"
    chunk_id = doc.metadata.get("chunk_id", "chunk_unknown")
    return f"{page_label}, {chunk_id}"


def format_documents_for_context(docs: List[Document]) -> str:
    if not docs:
        return "No PDF chunks were retrieved."

    blocks = []
    for i, doc in enumerate(docs, start=1):
        label = document_label(doc)
        source_name = doc.metadata.get("source_name", "uploaded PDF")
        text = normalize_space(doc.page_content)
        blocks.append(f"[Source {i}: {source_name}, {label}]\n{text}")
    return "\n\n".join(blocks)


def dedupe_documents(docs: Iterable[Document], limit: int = 12) -> List[Document]:
    seen = set()
    unique_docs = []

    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id")
        key = chunk_id or hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()

        if key in seen:
            continue

        seen.add(key)
        unique_docs.append(doc)

        if len(unique_docs) >= limit:
            break

    return unique_docs


# ----------------------------
# PDF loading and chunking
# ----------------------------

def load_pdf_documents(pdf_bytes: bytes, uploaded_filename: str) -> List[Document]:
    """Save uploaded bytes temporarily because PyPDFLoader expects a file path."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_bytes)
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    cleaned_pages: List[Document] = []
    for page_doc in pages:
        text = normalize_space(page_doc.page_content)
        if not text:
            continue

        metadata = dict(page_doc.metadata)
        # PyPDFLoader page metadata is commonly zero-based. Display one-based pages.
        if "page" in metadata and isinstance(metadata["page"], int):
            metadata["page"] = metadata["page"] + 1
        metadata["source_name"] = uploaded_filename

        cleaned_pages.append(Document(page_content=text, metadata=metadata))

    return cleaned_pages


def split_documents(pages: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(pages)

    for idx, chunk in enumerate(chunks):
        chunk.metadata = dict(chunk.metadata)
        chunk.metadata["chunk_id"] = f"chunk_{idx:04d}"

    return chunks


# ----------------------------
# Knowledge graph building
# ----------------------------

def extract_triples_with_llm(text: str, llm: ChatOpenAI) -> List[Dict[str, str]]:
    """Extract subject-relation-object triples from a chunk."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You extract compact knowledge-graph triples from PDF text.

Return only valid JSON in this exact shape:
{{"triples":[{{"subject":"...", "relation":"...", "object":"..."}}]}}

Rules:
- Extract at most {max_triples} high-value triples.
- Use short noun phrases for subject and object.
- Use clear relation labels such as DEFINES, REQUIRES, CAUSES, PART_OF, LOCATED_IN, MEASURES, OWNS, REPORTS, AUTHORED_BY, HAS_VALUE, HAS_DATE.
- Do not invent facts.
- If there are no useful triples, return {{"triples":[]}}.
""",
            ),
            ("human", "PDF chunk:\n{text}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({"text": text[:5000], "max_triples": MAX_TRIPLES_PER_CHUNK})
    data = parse_json_object(raw)

    triples = []
    for item in data.get("triples", []):
        subject = normalize_space(str(item.get("subject", "")))
        relation = normalize_space(str(item.get("relation", ""))).upper().replace(" ", "_")
        obj = normalize_space(str(item.get("object", "")))

        if subject and relation and obj and subject.lower() != obj.lower():
            triples.append(
                {
                    "subject": subject[:120],
                    "relation": relation[:80],
                    "object": obj[:120],
                }
            )

    return triples[:MAX_TRIPLES_PER_CHUNK]


def heuristic_triples(text: str) -> List[Dict[str, str]]:
    """
    Fallback entity/relation extraction when the LLM returns no triples.

    This is intentionally simple: it extracts repeated capitalized noun phrases and connects
    nearby entities with MENTIONED_WITH. LLM extraction remains the main KG method.
    """
    candidates = re.findall(
        r"\b[A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,4}\b",
        text,
    )
    entities = []
    for candidate in candidates:
        candidate = normalize_space(candidate)
        if len(candidate) < 3:
            continue
        if candidate.lower() in STOPWORDS:
            continue
        if candidate not in entities:
            entities.append(candidate)

    entities = entities[:6]
    triples = []
    for i in range(len(entities) - 1):
        triples.append(
            {
                "subject": entities[i],
                "relation": "MENTIONED_WITH",
                "object": entities[i + 1],
            }
        )
    return triples[:MAX_TRIPLES_PER_CHUNK]


def build_knowledge_graph(chunks: List[Document], llm: ChatOpenAI) -> Tuple[nx.MultiDiGraph, int]:
    graph = nx.MultiDiGraph()
    kg_errors = 0

    chunks_for_kg = chunks
    if KG_MAX_CHUNKS > 0:
        chunks_for_kg = chunks[:KG_MAX_CHUNKS]

    total = len(chunks_for_kg)
    progress = st.progress(0, text="Building NetworkX knowledge graph...")

    for index, chunk in enumerate(chunks_for_kg, start=1):
        chunk_id = chunk.metadata.get("chunk_id", f"chunk_{index:04d}")
        page = chunk.metadata.get("page")
        source_name = chunk.metadata.get("source_name", "uploaded PDF")

        try:
            triples = extract_triples_with_llm(chunk.page_content, llm)
        except Exception:
            kg_errors += 1
            triples = []

        if not triples:
            triples = heuristic_triples(chunk.page_content)

        for triple in triples:
            subject = triple["subject"]
            relation = triple["relation"]
            obj = triple["object"]

            graph.add_node(subject, label=subject)
            graph.add_node(obj, label=obj)
            graph.add_edge(
                subject,
                obj,
                relation=relation,
                chunk_id=chunk_id,
                page=page,
                source_name=source_name,
            )

        progress.progress(index / max(total, 1), text=f"Building NetworkX knowledge graph... {index}/{total}")

    progress.empty()
    return graph, kg_errors


def graph_node_score(query: str, node: str) -> float:
    query_lower = query.lower()
    node_lower = node.lower()

    q_tokens = token_set(query)
    n_tokens = token_set(node)

    score = 0.0
    if node_lower in query_lower:
        score += 5.0
    if query_lower in node_lower:
        score += 3.0

    overlap = q_tokens.intersection(n_tokens)
    score += 2.0 * len(overlap)

    score += SequenceMatcher(None, query_lower, node_lower).ratio()
    return score


def query_knowledge_graph(
    graph: nx.MultiDiGraph,
    query: str,
    chunk_map: Dict[str, Document],
    k: int = K_VALUE,
) -> Tuple[List[str], List[Document]]:
    """Return graph facts and source chunks related to top-k matching graph nodes."""
    if graph.number_of_nodes() == 0:
        return [], []

    scored_nodes = [
        (node, graph_node_score(query, str(node)))
        for node in graph.nodes
    ]
    scored_nodes.sort(key=lambda item: item[1], reverse=True)

    top_nodes = [node for node, score in scored_nodes[:k] if score > 0.2]

    facts: List[str] = []
    chunk_ids: List[str] = []
    seen_facts = set()

    for node in top_nodes:
        # Outgoing facts: node -> neighbor
        for _, target, data in graph.out_edges(node, data=True):
            fact = f"{node} --{data.get('relation', 'RELATED_TO')}--> {target}"
            if fact not in seen_facts:
                seen_facts.add(fact)
                facts.append(fact)
                if data.get("chunk_id"):
                    chunk_ids.append(data["chunk_id"])

        # Incoming facts: neighbor -> node
        for source, _, data in graph.in_edges(node, data=True):
            fact = f"{source} --{data.get('relation', 'RELATED_TO')}--> {node}"
            if fact not in seen_facts:
                seen_facts.add(fact)
                facts.append(fact)
                if data.get("chunk_id"):
                    chunk_ids.append(data["chunk_id"])

    docs = []
    seen_chunks = set()
    for chunk_id in chunk_ids:
        if chunk_id in seen_chunks:
            continue
        if chunk_id in chunk_map:
            docs.append(chunk_map[chunk_id])
            seen_chunks.add(chunk_id)
        if len(docs) >= k:
            break

    return facts[:10], docs


# ----------------------------
# Retrieval and answer generation
# ----------------------------

def reframe_question(question: str, llm: ChatOpenAI) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Rewrite the user's PDF question into one concise standalone retrieval query.
Keep important names, dates, numbers, and domain terms.
Do not answer the question.
Return only the rewritten query.
""",
            ),
            ("human", "{question}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    try:
        reframed = normalize_space(chain.invoke({"question": question}))
        return reframed or question
    except Exception:
        return question


def hybrid_retrieve(question: str) -> Tuple[str, List[Document], List[str]]:
    reframed_query = reframe_question(question, st.session_state.llm)

    vector_docs = st.session_state.vector_store.similarity_search(
        reframed_query,
        k=K_VALUE,
    )

    bm25_docs = st.session_state.bm25_retriever.invoke(reframed_query)[:K_VALUE]

    graph_facts, graph_docs = query_knowledge_graph(
        graph=st.session_state.knowledge_graph,
        query=reframed_query,
        chunk_map=st.session_state.chunk_map,
        k=K_VALUE,
    )

    combined_docs = dedupe_documents(
        list(vector_docs) + list(bm25_docs) + list(graph_docs),
        limit=K_VALUE * 3,
    )

    return reframed_query, combined_docs, graph_facts


def generate_answer(question: str, reframed_query: str, docs: List[Document], graph_facts: List[str]) -> str:
    context = format_documents_for_context(docs)
    graph_context = "\n".join(f"- {fact}" for fact in graph_facts) if graph_facts else "No matching graph facts found."

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a careful PDF-grounded assistant.

Answer using only the provided PDF context and knowledge-graph facts.
If the PDF context does not contain the answer, say:
"I could not find that in the uploaded PDF."

Requirements:
- Be clear and concise.
- Do not use outside knowledge.
- Mention supporting source labels such as [Source 1] when useful.
- If sources disagree, explain the conflict.
""",
            ),
            (
                "human",
                """
Original question:
{question}

Reframed retrieval query:
{reframed_query}

PDF context:
{context}

Knowledge-graph facts:
{graph_context}

Answer:
""",
            ),
        ]
    )

    chain = prompt | st.session_state.llm | StrOutputParser()
    return chain.invoke(
        {
            "question": question,
            "reframed_query": reframed_query,
            "context": context,
            "graph_context": graph_context,
        }
    )


# ----------------------------
# Index building
# ----------------------------

def build_indexes(pdf_bytes: bytes, uploaded_filename: str) -> Dict[str, Any]:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    pages = load_pdf_documents(pdf_bytes, uploaded_filename)

    if not pages:
        raise ValueError(
            "No readable text was found in this PDF. "
            "It may be scanned/image-only, encrypted, or empty. "
            "Use an OCR tool first, then upload the OCR text PDF."
        )

    chunks = split_documents(pages)

    if not chunks:
        raise ValueError("The PDF text was found, but no chunks could be created.")

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    progress = st.progress(0, text="Creating FAISS vector database...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    progress.progress(0.5, text="Creating BM25 index...")

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = K_VALUE

    progress.progress(1.0, text="FAISS and BM25 are ready.")
    progress.empty()

    knowledge_graph, kg_errors = build_knowledge_graph(chunks, llm)

    chunk_map = {
        chunk.metadata["chunk_id"]: chunk
        for chunk in chunks
        if "chunk_id" in chunk.metadata
    }

    return {
        "pages": pages,
        "chunks": chunks,
        "chunk_map": chunk_map,
        "llm": llm,
        "embeddings": embeddings,
        "vector_store": vector_store,
        "bm25_retriever": bm25_retriever,
        "knowledge_graph": knowledge_graph,
        "kg_errors": kg_errors,
    }


# ----------------------------
# Streamlit UI
# ----------------------------

def init_session_state() -> None:
    defaults = {
        "pdf_hash": None,
        "ready": False,
        "messages": [],
        "pages": [],
        "chunks": [],
        "chunk_map": {},
        "llm": None,
        "embeddings": None,
        "vector_store": None,
        "bm25_retriever": None,
        "knowledge_graph": nx.MultiDiGraph(),
        "kg_errors": 0,
        "last_error": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_pdf_state() -> None:
    st.session_state.ready = False
    st.session_state.messages = []
    st.session_state.pages = []
    st.session_state.chunks = []
    st.session_state.chunk_map = {}
    st.session_state.llm = None
    st.session_state.embeddings = None
    st.session_state.vector_store = None
    st.session_state.bm25_retriever = None
    st.session_state.knowledge_graph = nx.MultiDiGraph()
    st.session_state.kg_errors = 0
    st.session_state.last_error = None


def render_index_stats() -> None:
    graph = st.session_state.knowledge_graph

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Pages", len(st.session_state.pages))
    col2.metric("Chunks", len(st.session_state.chunks))
    col3.metric("KG Nodes", graph.number_of_nodes())
    col4.metric("KG Edges", graph.number_of_edges())

    if st.session_state.kg_errors:
        st.warning(
            f"Knowledge graph built with {st.session_state.kg_errors} LLM extraction error(s). "
            "Fallback entity co-occurrence triples were used for failed chunks."
        )


def render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("Retrieved sources"):
                    for idx, doc in enumerate(message["sources"], start=1):
                        st.markdown(f"**Source {idx}: {document_label(doc)}**")
                        st.write(normalize_space(doc.page_content)[:1200])


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG PDF Chatbot",
        page_icon="📄",
        layout="wide",
    )
    init_session_state()

    st.title("📄 Hybrid RAG PDF Chatbot")
    st.caption(
        "Upload a PDF, build FAISS + BM25 + NetworkX knowledge graph indexes, "
        "then ask grounded questions from the PDF."
    )

    with st.sidebar:
        st.header("Settings")
        st.write(f"Retrieval k: `{K_VALUE}`")
        st.write(f"Chunk size: `{CHUNK_SIZE}`")
        st.write(f"Chunk overlap: `{CHUNK_OVERLAP}`")
        st.write(f"Chat model: `{CHAT_MODEL}`")
        st.write(f"Embedding model: `{EMBEDDING_MODEL}`")

        if KG_MAX_CHUNKS > 0:
            st.write(f"KG max chunks: `{KG_MAX_CHUNKS}`")
        else:
            st.write("KG max chunks: `all`")

        st.divider()
        st.info(
            "Set your API key as an environment variable:\n\n"
            "`export OPENAI_API_KEY='your_key_here'`"
        )

    if not os.getenv("OPENAI_API_KEY"):
        st.error(
            "OPENAI_API_KEY is not set. Set it in your environment before running the app. "
            "Do not hard-code it in app.py."
        )
        st.stop()

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is None:
        st.info("Upload a PDF to build the retrieval database and knowledge graph.")
        st.stop()

    pdf_bytes = uploaded_file.getvalue()
    current_hash = sha256_bytes(pdf_bytes)

    if st.session_state.pdf_hash != current_hash:
        reset_pdf_state()
        st.session_state.pdf_hash = current_hash

        with st.spinner("Processing PDF. Building FAISS, BM25, and NetworkX knowledge graph..."):
            try:
                indexes = build_indexes(pdf_bytes, uploaded_file.name)

                for key, value in indexes.items():
                    st.session_state[key] = value

                st.session_state.ready = True
                st.session_state.last_error = None
                st.success("PDF processed. The vector database and knowledge graph are ready.")
            except Exception as exc:
                st.session_state.ready = False
                st.session_state.last_error = str(exc)
                st.error(f"Could not process PDF: {exc}")

    if not st.session_state.ready:
        st.warning("The query box will be enabled after processing finishes successfully.")
        st.stop()

    render_index_stats()
    render_chat_history()

    question = st.chat_input(
        "Ask a question about the uploaded PDF...",
        disabled=not st.session_state.ready,
    )

    if question:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving with FAISS + BM25 + NetworkX, then generating an answer..."):
                try:
                    reframed_query, docs, graph_facts = hybrid_retrieve(question)
                    answer = generate_answer(question, reframed_query, docs, graph_facts)

                    st.markdown(answer)

                    with st.expander("Retrieval details"):
                        st.markdown(f"**Reframed query:** {reframed_query}")
                        if graph_facts:
                            st.markdown("**Knowledge graph facts:**")
                            for fact in graph_facts:
                                st.write(f"- {fact}")
                        else:
                            st.write("No matching graph facts found.")

                    with st.expander("Retrieved sources"):
                        for idx, doc in enumerate(docs, start=1):
                            st.markdown(f"**Source {idx}: {document_label(doc)}**")
                            st.write(normalize_space(doc.page_content)[:1200])

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": docs,
                        }
                    )
                except Exception as exc:
                    error_message = f"Sorry, I could not answer because of this error: {exc}"
                    st.error(error_message)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_message,
                            "sources": [],
                        }
                    )


if __name__ == "__main__":
    main()
