import os
import shutil
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from rag_engine import ingest_pdf, ask_document

app = FastAPI(title="AI Document Q&A Assistant")


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def serve_home():
    """Serve the dark-mode web interface."""
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Receive an uploaded PDF, index its chunks into ChromaDB, and clean up."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        chunks = ingest_pdf(tmp_path, file.filename)
        if chunks == 0:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in this PDF (scanned image PDFs are not supported).",
            )

        return {
            "message": f"Indexed {chunks} chunks from '{file.filename}'.",
            "chunks": chunks,
            "filename": file.filename,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/ask")
def ask_question(payload: QuestionRequest):
    """Run semantic search and return a Gemini answer grounded in the uploaded PDF."""
    clean_question = payload.question.strip()
    if not clean_question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    try:
        return ask_document(clean_question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")