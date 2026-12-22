import time
import uuid
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
from google import genai
from google.genai import types, errors

load_dotenv()

# Enforce a 15-second timeout (in milliseconds) so requests do not hang indefinitely
ai_client = genai.Client(http_options=types.HttpOptions(timeout=15_000))

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")

# Fastest free-tier models first, each paired with its lowest supported thinking_level
# (Note: gemini-3.8-flash supports LOW/MEDIUM/HIGH, not MINIMAL)
MODEL_FALLBACKS = [
    ("gemini-3.5-flash-lite", types.ThinkingLevel.MINIMAL),
    ("gemini-helium", types.ThinkingLevel.MINIMAL),
    ("gemini-3.8-flash", types.ThinkingLevel.LOW),
]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split long page text into smaller overlapping pieces."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def ingest_pdf(file_path: str, filename: str) -> int:
    """Extract text page-by-page from a PDF, replace old chunks for that file, and index."""
    if collection.count() > 0:
        collection.delete(where={"source": filename})

    reader = PdfReader(file_path)
    total_chunks = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue

        chunks = chunk_text(text)
        ids = [f"{filename}_p{page_num}_{uuid.uuid4().hex[:8]}" for _ in chunks]
        metadatas = [{"source": filename, "page": page_num} for _ in chunks]

        collection.add(documents=chunks, metadatas=metadatas, ids=ids)
        total_chunks += len(chunks)

    return total_chunks


def _generate_with_fallback(prompt: str, system_instruction: str) -> tuple[str, str]:
    """Call Gemini with a hard timeout and fast fallback across free-tier models."""
    last_error = None

    for model_name, thinking_level in MODEL_FALLBACKS:
        t0 = time.perf_counter()
        try:
            print(f"[INFO] Trying {model_name} (thinking={thinking_level})...")
            response = ai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    thinking_config=types.ThinkingConfig(
                        thinking_level=thinking_level
                    ),
                ),
            )
            elapsed = time.perf_counter() - t0
            print(f"[OK] {model_name} answered in {elapsed:.1f}s")
            return response.text, model_name
        except Exception as e:
            elapsed = time.perf_counter() - t0
            last_error = e
            err_text = str(e).lower()
            err_type = type(e).__name__.lower()
            is_transient = (
                (isinstance(e, errors.APIError) and getattr(e, "code", None) in (429, 500, 503, 504))
                or any(k in err_text for k in ("429", "503", "504", "unavailable", "deadline_exceeded", "timed out", "timeout"))
                or "timeout" in err_type
            )
            if is_transient:
                print(f"[WARN] {model_name} failed/timed out after {elapsed:.1f}s: {e}")
                continue
            raise

    raise RuntimeError(
        "All Gemini models timed out or are busy right now. Please try again in a few seconds."
    ) from last_error


def ask_document(question: str) -> dict:
    """Search ChromaDB for relevant chunks and ask Gemini to answer strictly from them."""
    total_stored = collection.count()
    if total_stored == 0:
        return {
            "answer": "No documents uploaded yet. Please upload a PDF first.",
            "sources": [],
        }

    t_db = time.perf_counter()
    results = collection.query(query_texts=[question], n_results=min(3, total_stored))
    print(f"[INFO] ChromaDB search took {time.perf_counter() - t_db:.2f}s")

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []

    context = "\n\n".join(
        [f"(File: {m['source']}, Page {m['page']})\n{d}" for d, m in zip(docs, metas)]
    )

    system_instruction = (
        "Answer ONLY using the provided context. "
        "Keep your answer clear and concise. "
        "If the answer is not in the context, say: "
        "'I could not find this in the uploaded document.'"
    )

    answer_text, model_used = _generate_with_fallback(
        prompt=f"Context:\n{context}\n\nQuestion: {question}",
        system_instruction=system_instruction,
    )

    sources = [f"{m['source']} (Page {m['page']})" for m in metas]
    return {
        "answer": answer_text,
        "sources": list(dict.fromkeys(sources)),
        "model": model_used,
    }