import uuid
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
from google import genai
from google.genai import types

# 1. Load your secret GEMINI_API_KEY from the .env file
load_dotenv()

# 2. Initialize the Gemini API client (automatically reads GEMINI_API_KEY)
ai_client = genai.Client()

# 3. Initialize a local persistent ChromaDB folder (./chroma_db)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")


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
    """Extract text page-by-page from a PDF, chunk it, and store it in ChromaDB."""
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


def ask_document(question: str) -> dict:
    """Search ChromaDB for relevant chunks and ask Gemini to answer strictly from them."""
    total_stored = collection.count()
    if total_stored == 0:
        return {
            "answer": "No documents uploaded yet. Please upload a PDF first.",
            "sources": [],
        }

    # Fetch up to 3 most relevant chunks (never ask for more than what exists)
    top_k = min(3, total_stored)
    results = collection.query(query_texts=[question], n_results=top_k)

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []

    context = "\n\n".join(
        [f"(File: {m['source']}, Page {m['page']})\n{d}" for d, m in zip(docs, metas)]
    )

    response = ai_client.models.generate_content(
        model="gemini-3.8-flash",
        contents=f"Context:\n{context}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(
            system_instruction=(
                "Answer ONLY using the provided context. "
                "Keep your answer clear and concise. "
                "If the answer is not in the context, say: "
                "'I could not find this in the uploaded document.'"
            )
        ),
    )

    sources = [f"{m['source']} (Page {m['page']})" for m in metas]
    return {"answer": response.text, "sources": list(dict.fromkeys(sources))}