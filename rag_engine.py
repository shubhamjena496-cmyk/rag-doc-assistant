import time
import uuid
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
from google import genai
from google.genai import types, errors

load_dotenv()

ai_client = genai.Client()

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")

# Ordered fallback chain: if the primary model hits 503/429, try the next one automatically
MODEL_FALLBACKS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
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
    """Extract text page-by-page from a PDF, replace old chunks for the same file, and index."""
    # Prevent duplicate chunks if the user uploads the same PDF again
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
    """Call Gemini with retry and automatic model fallback on 503/429 spikes."""
    last_error = None

    for model_name in MODEL_FALLBACKS:
        for attempt in range(2):
            try:
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.2,
                    ),
                )
                return response.text, model_name
            except errors.APIError as e:
                last_error = e
                is_transient = getattr(e, "code", None) in (429, 500, 503) or any(
                    code in str(e) for code in ("429", "503", "UNAVAILABLE")
                )
                if is_transient:
                    print(f"[WARN] {model_name} busy (attempt {attempt + 1}): {e}")
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise  # Non-transient error (e.g. bad API key) should fail fast

    raise RuntimeError(
        "All Gemini models are temporarily busy due to high traffic. Please try again in a few seconds."
    ) from last_error


def ask_document(question: str) -> dict:
    """Search ChromaDB for relevant chunks and ask Gemini to answer strictly from them."""
    total_stored = collection.count()
    if total_stored == 0:
        return {
            "answer": "No documents uploaded yet. Please upload a PDF first.",
            "sources": [],
        }

    top_k = min(3, total_stored)
    results = collection.query(query_texts=[question], n_results=top_k)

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