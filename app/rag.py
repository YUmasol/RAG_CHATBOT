from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb import PersistentClient
from chromadb.api.models import Collection
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # <-- svarbu

from fastapi import UploadFile
from openai import OpenAI

from .ingest import chunk_text, sha256_bytes, sniff_text_from_extension
from .models import Citation, ContextChunk
from .settings import Settings

logger = logging.getLogger(__name__)


@dataclass
class Retrieved:
    text: str
    metadata: Dict[str, Any]
    score: float  # cosine similarity (1 - distance)


class RAGPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings

        # Naudojame Chroma built-in embedding funkciją, kuri turi name()/serialize()
        self.embedder = SentenceTransformerEmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL,
            normalize_embeddings=True,
        )

        self.client: PersistentClient = chromadb.PersistentClient(path=str(settings.chroma_path))

        # Užtikriname cosine atstumą
        self.collection: Collection = self.client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedder,
        )

        self._openai: Optional[OpenAI] = None
        if self.settings.OPENAI_API_KEY:
            try:
                self._openai = OpenAI(api_key=self.settings.OPENAI_API_KEY)
            except Exception as e:
                logger.warning("Nepavyko inicializuoti OpenAI kliento: %s", e)

    # ---------- INGEST ----------

    async def ingest_upload(self, file: UploadFile) -> Tuple[str, int, str]:
        """Grąžina (doc_hash, chunks_count, message)."""
        raw = await file.read()
        if len(raw) == 0:
            return ("", 0, f"{file.filename}: tuščias failas")

        # Teksto išgavimas (skaityti tiesiai iš upload'o bytes)
        try:
            text = sniff_text_from_extension(file.filename, raw)
        except Exception as e:
            logger.exception("Nepavyko išgauti teksto iš %s", file.filename)
            return ("", 0, f"{file.filename}: nepavyko nuskaityti turinio ({e})")

        if not text.strip():
            return ("", 0, f"{file.filename}: nerasta teksto")

        # HASH pagal failo bytes
        doc_hash = sha256_bytes(raw)
        chunks = chunk_text(text, self.settings.CHUNK_SIZE, self.settings.CHUNK_OVERLAP)

        # Pašaliname senus to paties doc_hash įrašus, kad nesidubliuotų
        try:
            self.collection.delete(where={"doc_hash": doc_hash})
        except Exception:
            pass

        ids = [f"{doc_hash}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": file.filename, "chunk_index": i, "doc_hash": doc_hash} for i in range(len(chunks))]

        try:
            self.collection.add(ids=ids, documents=chunks, metadatas=metadatas)
        except Exception as e:
            logger.exception("Chroma add() klaida")
            return (doc_hash, 0, f"{file.filename}: įvedimo į DB klaida: {e}")

        return (doc_hash, len(chunks), f"{file.filename}: įkelta sėkmingai ({len(chunks)} gabalų)")

    # ---------- SEARCH ----------

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Retrieved]:
        k = top_k or self.settings.TOP_K
        result = self.collection.query(query_texts=[query], n_results=k, include=["distances", "metadatas", "documents"])
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        items: List[Retrieved] = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = 1.0 - float(dist)  # cosine similarity
            items.append(Retrieved(text=doc, metadata=meta, score=score))
        items.sort(key=lambda r: r.score, reverse=True)
        return items

    # ---------- GENERATION ----------

    def _format_context_for_prompt(self, items: List[Retrieved]) -> Tuple[str, List[Citation], List[ContextChunk]]:
        lines: List[str] = []
        citations: List[Citation] = []
        contexts: List[ContextChunk] = []

        for it in items:
            source = it.metadata.get("source", "unknown")
            idx = int(it.metadata.get("chunk_index", 0))
            tag = f"[{source}#{idx}]"
            lines.append(f"{tag} {it.text}")
            citations.append(Citation(tag=tag, source=source, chunk_index=idx, score=round(it.score, 4)))
            contexts.append(ContextChunk(text=it.text, metadata=it.metadata, score=it.score))

        context = "\n\n".join(lines)
        return context, citations, contexts

    def _build_system_prompt(self) -> str:
        return (
            "You are a precise RAG assistant. Answer in the user's language. "
            "Use ONLY the provided context. After each claim, include citations in the format [source#chunk_index]. "
            "If the answer is not in the context, say you don't know and suggest uploading relevant documents."
        )

    def _openai_answer(self, question: str, context: str, max_tokens: int) -> str:
        if not self._openai:
            raise RuntimeError("OpenAI client is not initialized")

        try:
            resp = self._openai.responses.create(
                model="gpt-4o-mini",
                input=[
                    {"role": "system", "content": self._build_system_prompt()},
                    {"role": "user", "content": f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"},
                ],
                max_output_tokens=max_tokens,
            )
            if resp and getattr(resp, "output", None):
                parts = []
                for block in resp.output:
                    for c in getattr(block, "content", []) or []:
                        if getattr(c, "type", "") == "output_text":
                            parts.append(c.text)
                if parts:
                    return "\n".join(parts).strip()
        except Exception as e:
            logger.warning("OpenAI responses API nepavyko (%s). Bandome chat.completions...", e)

        # Fallback į chat.completions
        cc = self._openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": self._build_system_prompt()},
                {"role": "user", "content": f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"},
            ],
            temperature=0.2,
            max_tokens=max_tokens,
        )
        return (cc.choices[0].message.content or "").strip()

    def _simple_fallback_answer(self, question: str, context: str) -> str:
        return (
            "⚠️ OpenAI API raktas nenustatytas, todėl pateikiu geriausiai atitinkančius konteksto fragmentus.\n\n"
            f"Klausimas: {question}\n\n"
            f"Atrinkti fragmentai:\n{context}\n\n"
            "Jei reikia tikslesnio atsakymo, nustatykite OPENAI_API_KEY ir pakartokite užklausą."
        )

    def answer(self, question: str, top_k: Optional[int], max_tokens: int) -> Tuple[str, List[Citation], List[ContextChunk], List[str]]:
        debug: List[str] = []
        debug.append("🔎 Vykdoma semantinė paieška ChromaDB ...")
        items = self.retrieve(question, top_k=top_k)
        if not items:
            debug.append("⚠️ Neaptikta atitikmenų kolekcijoje.")
            return ("Atsakymo kontekste nerasta. Įkelkite dokumentų ir bandykite dar kartą.", [], [], debug)

        debug.append(f"📚 Rasta fragmentų: {len(items)}")
        context, citations, contexts = self._format_context_for_prompt(items)

        if self._openai:
            debug.append("🧠 Generuojamas atsakymas su OpenAI (gpt-4o-mini)...")
            try:
                answer = self._openai_answer(question, context, max_tokens=max_tokens)
                debug.append("✅ Atsakymas sugeneruotas.")
                return (answer, citations, contexts, debug)
            except Exception as e:
                logger.exception("OpenAI generavimo klaida")
                debug.append(f"❌ OpenAI klaida: {e}. Naudojamas paprastas fallback.")
                ans = self._simple_fallback_answer(question, context)
                return (ans, citations, contexts, debug)
        else:
            debug.append("ℹ️ OPENAI_API_KEY nerastas. Naudojamas paprastas fallback.")
            ans = self._simple_fallback_answer(question, context)
            return (ans, citations, contexts, debug)

    # ---------- STATS ----------

    def stats(self) -> Tuple[int, int]:
        total = self.collection.count()
        unique_docs = 0
        try:
            limit = 20000
            got = self.collection.get(include=["metadatas"], limit=limit)
            metas = got.get("metadatas", [])
            doc_hashes = set()
            for m in metas:
                dh = m.get("doc_hash")
                if dh:
                    doc_hashes.add(dh)
            unique_docs = len(doc_hashes)
        except Exception:
            pass
        return total, unique_docs
