"""Retrieval-Augmented Generation: chunk -> embed (Gemini) -> store (ChromaDB) -> retrieve."""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from services.document_service import extract_pages
from services.errors import DocumentError, GeminiError, ServiceError


def _collection_name(embedding_model: str) -> str:
    """Different embedding models produce incompatible vectors, so each gets its own collection."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", embedding_model).strip("_")[:60] or "default"
    return f"spendwise_{slug}"


class RagService:
    def __init__(self, config, db, embeddings=None):
        self.cfg = config
        self.db = db
        self._embeddings = embeddings  # injected in tests; otherwise Gemini embeddings (lazy)
        self._store = None
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ---------- plumbing ----------
    def _get_embeddings(self):
        if self._embeddings is None:
            if not self.cfg.GOOGLE_API_KEY:
                raise GeminiError("GOOGLE_API_KEY is not set. Add it to your .env file to enable embeddings.")
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=self.cfg.GEMINI_EMBEDDING_MODEL, google_api_key=self.cfg.GOOGLE_API_KEY)
        return self._embeddings

    def _get_store(self) -> Chroma:
        if self._store is None:
            Path(self.cfg.CHROMA_DIR).mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.cfg.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
            self._store = Chroma(
                client=client,
                collection_name=_collection_name(self.cfg.GEMINI_EMBEDDING_MODEL),
                embedding_function=self._get_embeddings(),
                collection_metadata={"hnsw:space": "cosine"},
            )
        return self._store

    @staticmethod
    def _map_error(exc: Exception) -> ServiceError:
        s = str(exc).lower()
        if any(k in s for k in ("api key", "api_key", "permission", "unauthenticated", "403", "401")):
            return GeminiError("Gemini rejected the API key while creating embeddings. Check GOOGLE_API_KEY in .env.")
        if any(k in s for k in ("429", "quota", "resource_exhausted", "rate limit")):
            return GeminiError("Gemini embedding quota/rate limit reached. Wait a minute and try again.")
        if any(k in s for k in ("404", "not found", "not supported")):
            return GeminiError("The embedding model name was not accepted. Run  python scripts/check_gemini.py  "
                               "and set GEMINI_EMBEDDING_MODEL in .env.")
        if any(k in s for k in ("timeout", "deadline", "connect", "network", "name or service not known", "errno", "getaddrinfo", "ssl")):
            return GeminiError("Could not reach Gemini to create embeddings. Check your internet connection and try again.")
        return GeminiError(f"Embedding request failed: {str(exc)[:200]}")

    def _add_batch(self, store, texts, metas, ids):
        delay = 2.0
        for attempt in range(3):
            try:
                store.add_texts(texts=texts, metadatas=metas, ids=ids)
                return
            except Exception as exc:  # network / rate-limit: retry with backoff
                mapped = self._map_error(exc)
                retryable = any(k in mapped.message.lower() for k in ("rate limit", "internet", "failed"))
                if attempt == 2 or not retryable:
                    raise mapped
                time.sleep(delay)
                delay *= 2

    # ---------- ingest ----------
    def ingest_pdf(self, doc_id: str, display_name: str, path: Path) -> dict:
        """Extract -> chunk -> embed -> store. Updates the documents table; raises on failure."""
        try:
            pages, stats = extract_pages(path, self.cfg.MAX_PDF_PAGES)
            self.db.update_document(doc_id, pages=stats["pages"])
            uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            texts, metas, ids = [], [], []
            for p in pages:
                for idx, chunk in enumerate(self.splitter.split_text(p["text"])):
                    chunk_id = f"{doc_id}-p{p['page']}-c{idx}"
                    texts.append(chunk)
                    ids.append(chunk_id)
                    metas.append({"doc_id": doc_id, "doc_name": display_name, "page": p["page"],
                                  "chunk_index": idx, "chunk_id": chunk_id, "uploaded_at": uploaded_at})
            if not texts:
                raise DocumentError("No text chunks could be created from this PDF.")
            store = self._get_store()
            try:
                for i in range(0, len(texts), self.cfg.EMBED_BATCH_SIZE):
                    s = slice(i, i + self.cfg.EMBED_BATCH_SIZE)
                    self._add_batch(store, texts[s], metas[s], ids[s])
            except Exception:
                self._delete_vectors(doc_id)  # never leave a half-indexed document behind
                raise
            self.db.update_document(doc_id, chunks=len(texts), status="ready", error=None)
            return {**stats, "chunks": len(texts)}
        except ServiceError as exc:
            self.db.update_document(doc_id, status="failed", error=exc.message)
            raise
        except Exception as exc:
            self.db.update_document(doc_id, status="failed", error=str(exc)[:300])
            raise DocumentError(f"Could not process this document: {str(exc)[:200]}")

    # ---------- retrieve ----------
    def has_documents(self) -> bool:
        return bool(self.db.list_documents(only_ready=True))

    def retrieve(self, query: str, k: int | None = None, max_distance: float | None = None) -> list[dict]:
        k = k or self.cfg.RAG_TOP_K
        max_distance = self.cfg.RAG_MAX_DISTANCE if max_distance is None else max_distance
        if not self.has_documents():
            return []
        try:
            pairs = self._get_store().similarity_search_with_score(query, k=k)
        except ServiceError:
            raise
        except Exception as exc:
            raise self._map_error(exc)
        out = []
        for doc, distance in pairs:
            if distance > max_distance:
                continue
            m = doc.metadata
            out.append({
                "doc_id": m.get("doc_id"), "doc_name": m.get("doc_name"), "page": m.get("page"),
                "chunk_id": m.get("chunk_id"), "text": doc.page_content,
                "distance": round(float(distance), 4), "similarity": round(1 - float(distance), 4),
            })
        return out

    # ---------- manage ----------
    def _delete_vectors(self, doc_id: str):
        try:
            self._get_store()._collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass

    def delete_document(self, doc_id: str, upload_dir: Path) -> bool:
        doc = self.db.get_document(doc_id)
        if not doc:
            return False
        self._delete_vectors(doc_id)
        stored = Path(upload_dir) / Path(doc["stored_name"]).name  # strip any path parts
        try:
            stored.unlink(missing_ok=True)
        except OSError:
            pass
        self.db.delete_document(doc_id)
        return True
