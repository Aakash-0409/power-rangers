"""
StudyMate - prototype (REVISED)

This revision fixes a common PyMuPDF (fitz) import problem where importing `fitz` raises
`ModuleNotFoundError: No module named 'frontend'` because of version mismatch or a broken
installation. The code now:

- Detects whether PyMuPDF (fitz) can be imported safely and falls back to alternative
  PDF text extraction libraries (pypdf or pdfminer.six) when PyMuPDF is unavailable.
- Uses a FAISS fallback (pure numpy) if `faiss` isn't installed so the rest of the
  system can still be tested.
- Avoids hard crashes on import-time library errors and provides clear, actionable
  error messages and installation suggestions.
- Adds simple unit tests for chunking and index search (run when Streamlit is not present).

Notes for running:
- Recommended installs (one of these PDF extractors should be available):
  - Preferred: `pip install pymupdf` (match a compatible version for your env)
  - Alternatives: `pip install pypdf` OR `pip install pdfminer.six`
  - Other requirements: `pip install streamlit sentence-transformers faiss-cpu numpy requests`

Usage:
- To run the Streamlit UI: `streamlit run revised_studymate_prototype.py`
- To run the lightweight tests without Streamlit: `python revised_studymate_prototype.py`

"""

import os
import io
import json
import time
import logging
from typing import List, Tuple, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------- Robust imports -------------------------

# numpy (required)
import numpy as np

# faiss: optional; provide a numpy fallback if not present
try:
    import faiss  # type: ignore
    _HAS_FAISS = True
    logger.info("faiss detected: using FAISS for vector search")
except Exception:
    faiss = None  # type: ignore
    _HAS_FAISS = False
    logger.warning("faiss not found: falling back to a numpy-based index (slower but works)")

# PyMuPDF (fitz) optionally — this may fail in some environments (see user-reported error).
try:
    import fitz  # PyMuPDF
    _PDF_ENGINE = "pymupdf"
    _FITZ_IMPORT_ERROR = None
    logger.info("PyMuPDF (fitz) available: using it for PDF text extraction")
except Exception as e:
    fitz = None  # type: ignore
    _PDF_ENGINE = None
    _FITZ_IMPORT_ERROR = e
    logger.warning(f"PyMuPDF (fitz) import failed: {e}")

# Try pypdf (modern PyPDF2 replacement) as a fallback
PdfReader = None
try:
    from pypdf import PdfReader  # type: ignore
    if _PDF_ENGINE is None:
        _PDF_ENGINE = "pypdf"
    logger.info("pypdf available as a fallback PDF engine")
except Exception:
    try:
        # older PyPDF2 naming
        from PyPDF2 import PdfReader  # type: ignore
        if _PDF_ENGINE is None:
            _PDF_ENGINE = "pypdf"
        logger.info("PyPDF2 available as a fallback PDF engine")
    except Exception:
        PdfReader = None
        logger.info("pypdf / PyPDF2 not available")

# Try pdfminer.six as another fallback
pdfminer_extract_text = None
try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text  # type: ignore
    if _PDF_ENGINE is None:
        _PDF_ENGINE = "pdfminer"
    logger.info("pdfminer.six available as a fallback PDF engine")
except Exception:
    pdfminer_extract_text = None
    logger.info("pdfminer.six not available")

# Streamlit (optional) — when not present we run tests instead of launching UI
try:
    import streamlit as st  # type: ignore
except Exception:
    st = None  # type: ignore
    logger.info("Streamlit not found: UI will be disabled; running tests if executed as script")

# SentenceTransformers (embedding model) - not strictly required for tests
try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:
    SentenceTransformer = None  # type: ignore
    logger.info("sentence_transformers not available: embedding model calls will fail if used")

import requests

# ------------------------- Config -------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# ------------------------- PDF extraction -------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using the best available backend.

    Order tried:
    1. PyMuPDF (fitz)
    2. pypdf / PyPDF2
    3. pdfminer.six

    If none are available, raises a RuntimeError with instructions for fixing installation.
    """
    # 1) PyMuPDF (fast, reliable if installed correctly)
    if fitz is not None:
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            texts = []
            for page in doc:
                # use 'text' extraction mode which is usually best for plain text
                texts.append(page.get_text("text"))
            return "\n".join(texts)
        except Exception as e:
            # If fitz import succeeded earlier but runtime fails, log and fall back
            logger.warning(f"PyMuPDF extraction failed at runtime: {e}; falling back to other libraries")

    # 2) pypdf / PyPDF2
    if PdfReader is not None:
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            texts = []
            for p in reader.pages:
                # PdfReader.pages[i].extract_text() is the recommended API
                try:
                    txt = p.extract_text()
                except Exception:
                    txt = ""
                if txt:
                    texts.append(txt)
            return "\n".join(texts)
        except Exception as e:
            logger.warning(f"pypdf extraction failed: {e}; trying pdfminer")

    # 3) pdfminer
    if pdfminer_extract_text is not None:
        try:
            # pdfminer accepts a file-like object
            text = pdfminer_extract_text(io.BytesIO(file_bytes))
            if text:
                return text
            else:
                logger.warning("pdfminer returned empty text")
        except Exception as e:
            logger.warning(f"pdfminer extraction failed: {e}")

    # If we reach here, no workable extractor is available
    msg_lines = [
        "No PDF text extraction library is available or all available extractors failed.",
        "Install one of the following and try again:",
        "  - PyMuPDF (recommended): pip install pymupdf",
        "  - pypdf (lightweight fallback): pip install pypdf",
        "  - pdfminer.six (another fallback): pip install pdfminer.six",
    ]

    # If we previously tried importing fitz and got a specific error, include it for debugging
    if _FITZ_IMPORT_ERROR is not None:
        msg_lines.append("\nPyMuPDF import error (captured):")
        msg_lines.append(str(_FITZ_IMPORT_ERROR))
        msg_lines.append(
            "\nHint: the 'frontend' ModuleNotFoundError typically means your PyMuPDF installation is broken\n"
            "or you're using an incompatible binary wheel. Try reinstalling a compatible version, e.g.:\n"
            "  pip uninstall pymupdf && pip install pymupdf\n"
            "Or install one of the fallbacks listed above."
        )

    raise RuntimeError("\n".join(msg_lines))

# ------------------------- Text chunking -------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Tuple[str, Tuple[int, int]]]:
    """Split text into overlapping chunks returning (chunk_text, (start_token_idx, end_token_idx))."""
    tokens = text.split()
    chunks: List[Tuple[str, Tuple[int, int]]] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end])
        chunks.append((chunk, (start, end)))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks

# ------------------------- FAISS / fallback index wrapper -------------------------

class FaissIndexWrapper:
    """A thin wrapper that uses FAISS when available, otherwise a numpy-based brute-force index.

    API:
      - add(vectors: np.ndarray, metadatas: List[Dict])
      - search(query_vec: np.ndarray, top_k: int) -> List[Tuple[float, Dict]] (returns (distance, metadata))
    """
    def __init__(self, dim: int):
        self.dim = dim
        self.metadata: List[Dict] = []
        if _HAS_FAISS:
            self.index = faiss.IndexFlatL2(dim)
            self._embeddings_count = 0
        else:
            # numpy fallback: store embeddings in a list and stack on-demand
            self._emb_array: Optional[np.ndarray] = None
            self._list_embeddings: List[np.ndarray] = []

    def add(self, vectors: np.ndarray, metadatas: List[Dict]):
        if vectors is None or vectors.size == 0:
            return
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Vectors must have dimension {self.dim}, got {vectors.shape[1]}")

        if _HAS_FAISS:
            self.index.add(vectors.astype('float32'))
            self._embeddings_count += vectors.shape[0]
            for m in metadatas:
                self.metadata.append(m)
        else:
            # append to list and update stacked array lazily
            for v, m in zip(vectors, metadatas):
                self._list_embeddings.append(v.astype('float32'))
                self.metadata.append(m)
            self._emb_array = None  # mark for rebuild

    def _ensure_emb_array(self):
        if _HAS_FAISS:
            return
        if self._emb_array is None and len(self._list_embeddings) > 0:
            self._emb_array = np.vstack(self._list_embeddings).astype('float32')

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[float, Dict]]:
        if query_vec.shape[0] != self.dim:
            raise ValueError(f"query vector must have dimension {self.dim}")

        if _HAS_FAISS:
            D, I = self.index.search(np.array([query_vec]).astype('float32'), top_k)
            results: List[Tuple[float, Dict]] = []
            for dist, idx in zip(D[0], I[0]):
                if idx < 0 or idx >= len(self.metadata):
                    continue
                results.append((float(dist), self.metadata[idx]))
            return results
        else:
            # Brute-force L2 distances
            self._ensure_emb_array()
            if self._emb_array is None or self._emb_array.shape[0] == 0:
                return []
            diffs = self._emb_array - query_vec.astype('float32')
            dists = np.linalg.norm(diffs, axis=1)
            top_idx = np.argsort(dists)[:top_k]
            results = [(float(dists[i]), self.metadata[i]) for i in top_idx]
            return results

# ------------------------- LLM (watsonx) call placeholder -------------------------

def watsonx_generate(prompt: str, max_tokens: int = 512) -> str:
    """Generic placeholder for calling an LLM endpoint (IBM watsonx or similar).

    This function intentionally keeps the request generic. Replace its body with your
    organization's actual API contract. It will raise a RuntimeError if required env
    variables are missing.
    """
    api_url = os.getenv("WATSONX_API_URL")
    api_key = os.getenv("WATSONX_API_KEY")
    if not api_url or not api_key:
        raise RuntimeError("WATSONX_API_URL and WATSONX_API_KEY must be set as environment variables.")

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {"model": "mixtral-8x7b-instruct", "input": prompt, "max_output_tokens": max_tokens, "temperature": 0.0}

    resp = requests.post(api_url, headers=headers, json=payload, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"watsonx request failed: {resp.status_code} {resp.text}")
    data = resp.json()
    if "output" in data and isinstance(data["output"], dict):
        return data["output"].get("text", json.dumps(data))
    if "generations" in data:
        return "\n".join([g.get("text", "") for g in data["generations"]])
    return json.dumps(data)

# ------------------------- Orchestration -------------------------

def build_index_from_pdfs(pdf_files: List[bytes], model: "SentenceTransformer") -> Tuple[FaissIndexWrapper, List[Dict]]:
    """Extracts text, chunks it, computes embeddings and builds a FAISS (or fallback) index.

    `model` should be a SentenceTransformer instance. If `model` is None, this function will raise.
    """
    if model is None:
        raise RuntimeError("An embedding model is required (SentenceTransformer instance).")

    docs_meta: List[Dict] = []
    texts: List[str] = []

    for i, file_bytes in enumerate(pdf_files):
        txt = extract_text_from_pdf(file_bytes)
        texts.append(txt)
        docs_meta.append({"doc_id": i, "text_length": len(txt)})

    all_chunks: List[Dict] = []
    for i, text in enumerate(texts):
        chunks = chunk_text(text)
        for chunk_text_, (s, e) in chunks:
            meta = {"doc_id": i, "chunk_start": s, "chunk_end": e, "content": chunk_text_}
            all_chunks.append(meta)

    contents = [c["content"] for c in all_chunks]
    if len(contents) == 0:
        # empty index
        index = FaissIndexWrapper(dim=model.get_sentence_embedding_dimension())
        return index, all_chunks

    # compute embeddings in batches
    batch_size = 64
    embs_list: List[np.ndarray] = []
    for i in range(0, len(contents), batch_size):
        batch = contents[i:i + batch_size]
        vecs = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        embs_list.append(vecs.astype('float32'))
    embs = np.vstack(embs_list)

    index = FaissIndexWrapper(dim=model.get_sentence_embedding_dimension())
    index.add(embs, all_chunks)
    return index, all_chunks


def answer_question(question: str, index: FaissIndexWrapper, model: "SentenceTransformer", top_k: int = 5) -> Dict:
    q_emb = model.encode([question], convert_to_numpy=True)[0]
    hits = index.search(q_emb, top_k=top_k)

    context_texts: List[str] = []
    sources: List[Dict] = []
    for dist, meta in hits:
        sources.append({"doc_id": meta.get("doc_id"), "chunk_start": meta.get("chunk_start"), "chunk_end": meta.get("chunk_end")})
        context_texts.append(meta.get("content"))

    prompt = (
        "You are StudyMate, an academic assistant. Use the provided CONTEXT excerpts from student's PDFs to answer the QUESTION. "
        "Cite sources by their index in the SOURCES list. If the answer is not in the context, say so and avoid hallucination.\n\n"
        "CONTEXT:\n" + "\n---\n".join(context_texts) + "\n\n"
        "QUESTION:\n" + question + "\n\n"
        "SOURCES:\n" + json.dumps(sources) + "\n\n"
        "Answer concisely and include which source(s) support each statement."
    )

    llm_response = watsonx_generate(prompt, max_tokens=512)
    return {"answer": llm_response, "sources": sources, "context": context_texts}

# ------------------------- Streamlit UI -------------------------

def main():
    if st is None:
        raise RuntimeError("Streamlit is not available in this environment. Install it (pip install streamlit) to run the UI.")

    st.set_page_config(page_title="StudyMate — PDF Q&A", layout="wide")
    st.title("StudyMate — AI Q&A from PDFs")

    st.markdown("Upload one or more PDFs, then ask a question about the content. Answers are grounded to uploaded documents.")

    with st.sidebar:
        st.header("Index & Model")
        if SentenceTransformer is None:
            st.error("sentence-transformers is not installed. Install with `pip install sentence-transformers`")
            return
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        st.write(f"Embedding model: {EMBEDDING_MODEL_NAME}")
        st.write(f"Embedding dim: {model.get_sentence_embedding_dimension()}")

    uploaded_files = st.file_uploader("Upload PDFs (multiple allowed)", type=["pdf"], accept_multiple_files=True)

    if uploaded_files:
        pdf_bytes_list = [f.read() for f in uploaded_files]

        if st.button("Build / Rebuild index"):
            with st.spinner("Extracting text and building index — this may take a moment..."):
                index, all_chunks = build_index_from_pdfs(pdf_bytes_list, model)
                st.session_state["index"] = index
                st.session_state["chunks"] = all_chunks
                st.success(f"Index built with {len(all_chunks)} chunks.")

    if "index" not in st.session_state:
        st.info("Upload PDFs and click 'Build / Rebuild index' to start.")
    else:
        question = st.text_input("Ask a question about your uploaded PDFs:")
        col1, col2 = st.columns([3, 1])
        with col2:
            top_k = st.number_input("Top K", min_value=1, max_value=20, value=5)
            ask_btn = st.button("Ask")

        if ask_btn and question.strip():
            with st.spinner("Searching and generating answer..."):
                try:
                    resp = answer_question(question, st.session_state["index"], model, top_k=top_k)
                    st.subheader("Answer")
                    st.write(resp["answer"])

                    st.subheader("Sources (top results)")
                    for i, s in enumerate(resp["sources"]):
                        st.markdown(f"**Source {i}** — doc_id: {s['doc_id']} (chunk {s['chunk_start']} to {s['chunk_end']})")
                        st.code(resp["context"][i][:1000] + ("..." if len(resp["context"][i]) > 1000 else ""))
                except Exception as e:
                    st.error(f"Error: {e}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("Environment variables required for LLM calls:\n- WATSONX_API_URL\n- WATSONX_API_KEY")

# ------------------------- Lightweight tests -------------------------

def _test_chunking():
    t = "".join([f"word{i} " for i in range(300)])
    chunks = chunk_text(t, chunk_size=50, overlap=10)
    assert len(chunks) > 0, "chunk_text should produce at least one chunk"
    # verify overlap
    if len(chunks) >= 2:
        _, (s0, e0) = chunks[0]
        _, (s1, e1) = chunks[1]
        assert s1 < e0, "chunks should overlap"
    print("chunking test passed")


def _test_index_wrapper():
    dim = 4
    idx = FaissIndexWrapper(dim=dim)
    vecs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype='float32')
    metas = [{"id": 0}, {"id": 1}, {"id": 2}]
    idx.add(vecs, metas)
    q = np.array([0.9, 0.1, 0.0, 0.0], dtype='float32')
    results = idx.search(q, top_k=2)
    assert len(results) >= 1
    # best match should be id 0
    best_meta = results[0][1]
    assert best_meta["id"] == 0, f"expected best match id 0, got {best_meta}"
    print("index wrapper test passed")


def run_tests():
    print("Running lightweight tests...")
    _test_chunking()
    _test_index_wrapper()
    print("All tests passed.")

# ------------------------- Entrypoint -------------------------

if __name__ == "__main__":
    # If Streamlit is absent, run the tests. Otherwise, launch the Streamlit app.
    if st is None:
        run_tests()
    else:
        main()
