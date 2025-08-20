from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .models import (
    UploadResponse,
    UploadResult,
    QueryRequest,
    QueryResponse,
    StatsResponse,
    HealthResponse,
)
from .rag import RAGPipeline
from .settings import get_settings

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("app")

settings = get_settings()
pipeline = RAGPipeline(settings=settings)

app = FastAPI(title="RAG + ChromaDB + FastAPI", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # prireikus susiaurinkite
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static
static_dir = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    index = static_dir / "chat.html"
    if not index.exists():
        return HTMLResponse("<h1>UI nerastas</h1>", status_code=500)
    return HTMLResponse(index.read_text(encoding="utf-8"))


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    import platform
    import chromadb
    import fastapi
    import pandas
    import numpy
    import sklearn
    import pypdf
    import docx
    import tiktoken
    import sentence_transformers
    import openai

    return HealthResponse(
        status="ok",
        versions={
            "python": platform.python_version(),
            "fastapi": fastapi.__version__,
            "chromadb": chromadb.__version__,
            "pandas": pandas.__version__,
            "numpy": numpy.__version__,
            "scikit_learn": sklearn.__version__,
            "pypdf": pypdf.__version__,
            "python_docx": docx.__version__,
            "tiktoken": tiktoken.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "openai": openai.__version__,
        },
    )


@app.post("/upload", response_model=UploadResponse)
async def upload(files: List[UploadFile] = File(...)) -> UploadResponse:
    if not files:
        raise HTTPException(status_code=400, detail="Failai nepateikti.")
    results: List[UploadResult] = []
    for f in files:
        if not f.filename:
            results.append(UploadResult(filename="(be pavadinimo)", doc_hash="", chunks_added=0, message="Blogas failas"))
            continue
        try:
            doc_hash, count, msg = await pipeline.ingest_upload(f)
            results.append(UploadResult(filename=f.filename, doc_hash=doc_hash, chunks_added=count, message=msg))
        except Exception as e:
            logger.exception("Upload klaida")
            results.append(UploadResult(filename=f.filename, doc_hash="", chunks_added=0, message=str(e)))
    return UploadResponse(status="ok", results=results)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Klausimas tuščias.")
    answer, citations, contexts, debug = pipeline.answer(
        question=req.question.strip(),
        top_k=req.top_k,
        max_tokens=req.max_tokens or 350,
    )
    return QueryResponse(status="ok", answer=answer, citations=citations, contexts=contexts, debug=debug)


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    total, uniq = pipeline.stats()
    return StatsResponse(
        collection_name=settings.COLLECTION_NAME,
        total_chunks=total,
        unique_docs=uniq,
        chroma_dir=str(settings.chroma_path),
        embedding_model=settings.EMBEDDING_MODEL,
    )
