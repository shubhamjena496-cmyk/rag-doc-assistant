# AI Document Q&A Assistant (RAG) — v1.0

A local Retrieval-Augmented Generation (RAG) web app built from scratch using **Python, FastAPI, ChromaDB, and the Gemini API**. Upload a text-based PDF and ask questions to get answers grounded in the document with page citations.

This is **v1**—intentionally kept small and local-first so I could learn every moving part myself before scaling it into a multi-user study and exam-prep tool.

![AI Document Q&A Assistant UI](assets/demo.png)

## Why I Built This (Intention)

It is easy to spin up a "chat with PDF" tutorial in 15 lines using a heavy wrapper framework, without really understanding what happens under the hood. I skipped high-level frameworks on purpose to write the ingestion, chunking, vector storage, retrieval, and grounding logic directly in Python.

My bigger goal is to evolve this from a basic single-PDF lookup tool into a reliable **technical & exam-prep assistant** (starting with university IT syllabus notes and textbooks) that can handle formulas, tables, and applied "out-of-the-box" questions—not just direct text lookup.

## How v1 Works

```text
PDF Upload -> pypdf Text Extraction -> 500-char Chunks (50-char overlap)
           -> ChromaDB Local Vector Store (with filename + page metadata)
           -> Semantic Search (top-k chunks)
           -> Gemini API (strict grounding instructions)
           -> Answer + Page Citations
```

### What Is Built Today
- **Overlapping text chunking (`rag_engine.py`):** Splits extracted page text into 500-character blocks with a 50-character overlap so sentences are less likely to break mid-thought across chunk boundaries.
- **Persistent local vector store:** Indexes chunks in `./chroma_db` along with `source` and `page` metadata so answers cite where the information came from and survive server restarts.
- **Grounding prompt:** Uses system instructions to steer Gemini to answer from retrieved chunks and reply `"I could not find this in the uploaded document."` when the context does not cover the question.
- **FastAPI backend (`main.py`):** Provides `/upload` (with temp-file cleanup), `/ask`, Pydantic request validation, and auto-generated Swagger docs at `/docs`.
- **Simple dark-mode UI (`static/index.html`):** Vanilla HTML, CSS, and JavaScript frontend with upload status feedback and source citation badges.

## Efforts & What I Learned Building v1

- Tested end-to-end against real technical material (including indexing 130 chunks from *The Ultimate Python Handbook.pdf*) to check both direct lookups and off-topic refusal behavior.
- Debugged real-world failure modes instead of just the happy path:
  - Hit transient `503 UNAVAILABLE` traffic spikes on the Gemini API free tier, which led me to investigate retry handling, request timeouts, and automatic model fallback logic.
  - Caught that re-uploading the same PDF into a persistent local ChromaDB collection creates duplicate chunks unless old records for that filename are cleared first.
  - Kept secrets (`GEMINI_API_KEY`), local vector data (`chroma_db/`), and `venv/` strictly isolated via `.env` and `.gitignore`.
- Structured commits cleanly using Conventional Commits (`feat:`, `fix:`, `docs:`) as each stage passed local testing.

## Known Limitations in v1 (Honest Gaps)

Because v1 is a baseline build, here is where it currently falls short:
1. **Formulas, tables, and layouts:** Plain `pypdf` extraction flattens complex layouts, multi-column pages, and mathematical notation.
2. **Applied / "out-of-the-box" questions:** Fixed 500-character chunks can split a formula from its variable definitions, and the strict lookup prompt currently refuses to *apply* a formula from the PDF to a brand-new numerical or scenario question.
3. **Single-query vector search:** Semantic search alone can miss exact variable names, code terms, error codes, or theorem numbers.
4. **Local-only hosting constraints:** Local ChromaDB files and default local embedding models do not fit comfortably on ephemeral free cloud servers with tight RAM limits and no persistent disk.

## Upgrade Roadmap (v1 -> v2 -> Real Users)

I am actively upgrading this repository in small, measurable steps:

### Phase 1: Smarter Retrieval & Applied Reasoning (v2)
- [ ] **Layout-aware PDF parsing:** Replace `pypdf` with `PyMuPDF` 2.x Markdown extraction to keep headings, lists, and tables intact, plus an optional multimodal Gemini pass to transcribe complex equations/diagrams into LaTeX.
- [ ] **Section-aware & parent-child chunking:** Split along Markdown headings so formulas stay attached to their rules and definitions.
- [ ] **Hybrid search + RRF:** Combine dense semantic vectors with BM25 sparse keyword search using Reciprocal Rank Fusion so both meaning and exact terms rank well.
- [ ] **Concept query expansion & 2-step Agentic loop:** Use a fast model (`gemini-3.5-flash-lite`) to unpack applied questions into the underlying formulas/concepts needed, retrieve context, check if evidence is sufficient, and run a follow-up lookup if something is missing.
- [ ] **Dual Mode UI (Strict Lookup vs. Apply & Solve):** Let users toggle between quote-strict factual answers and step-by-step reasoning using the PDF's theory/formulas, backed by a safe Python/SymPy calculator tool for arithmetic.
- [ ] **Streaming (SSE), KaTeX math & clickable citations:** Stream answers token-by-token, render math cleanly, and show the exact source chunk when clicking a page badge.

### Phase 2: Public Deployment & Real-User Readiness
- [ ] **API-based embeddings:** Move off local embedding models to Gemini Embedding API (`gemini-embedding-001` / `gemini-embedding-2`) so cloud backend memory stays lightweight.
- [ ] **Persistent cloud vector DB:** Migrate from local `./chroma_db` to Qdrant Cloud (free tier) with native hybrid search and `session_id` payload isolation so users only query their own files.
- [ ] **Free-tier public hosting:** Split frontend (GitHub Pages / static CDN) and FastAPI backend (Render free web service) with CORS, `slowapi` rate limiting, file-size/magic-byte checks, and a clear privacy notice for free-tier uploads.
- [ ] **One-click sample PDF:** Pre-load a safe sample textbook/handbook so visitors can try the app immediately without uploading their own file.

### Phase 3: Evaluation & Focused Use Case
- [ ] **Automated benchmark (`eval.py`):** Track a 20-question test set across *Direct Lookup*, *Applied Formula/Theory*, and *Unanswerable Refusal*, and publish before-vs-after hit rate and latency numbers in this README.
- [ ] **College Exam-Prep focus:** Add a feedback button (thumbs up/down) and a "Generate 5 Practice Questions + Solutions" workflow aimed at university IT notes and exam prep.

## Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/shubhamjena496-cmyk/rag-doc-assistant.git](https://github.com/shubhamjena496-cmyk/rag-doc-assistant.git)
   cd rag-doc-assistant
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Add your Gemini API key**
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

5. **Start the server**
   ```bash
   uvicorn main:app --reload
   ```
   Open **http://127.0.0.1:8000** for the app UI, or **http://127.0.0.1:8000/docs** for interactive Swagger API docs.

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the dark-mode Q&A web interface |
| `POST` | `/upload` | Extracts text from a PDF, chunks it, and stores embeddings in ChromaDB |
| `POST` | `/ask` | Searches ChromaDB and returns a grounded Gemini answer with page citations |

## Tech Stack (v1)

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic
- **RAG & AI:** `pypdf`, ChromaDB, Google GenAI SDK (`google-genai`), `python-dotenv`
- **Frontend:** HTML5, CSS3, Vanilla JavaScript

## Built By

**Shubham Jena** — Final-year B.Sc. IT student (Mumbai) learning Applied AI engineering by building systems from scratch.
GitHub: [github.com/shubhamjena496-cmyk](https://github.com/shubhamjena496-cmyk)