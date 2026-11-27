import pytest

from config import Config
from conftest import FakeEmbeddings, GUIDE_PAGES, make_pdf
from services.db import Database
from services.document_service import extract_pages, save_pdf, validate_upload
from services.errors import DocumentError, ScannedPdfError
from services.rag_service import RagService


class Upload:  # minimal stand-in for werkzeug FileStorage
    def __init__(self, name, data):
        import io
        self.filename, self._b = name, io.BytesIO(data)

    def read(self, n=-1):
        return self._b.read(n)


@pytest.fixture()
def rag(tmp_path):
    cfg = type("C", (Config,), {"CHROMA_DIR": tmp_path / "chroma", "UPLOAD_DIR": tmp_path / "up", "DB_PATH": tmp_path / "t.db"})
    db = Database(cfg.DB_PATH)
    return RagService(cfg, db, embeddings=FakeEmbeddings()), db, cfg


def _ingest(rag_tuple, pages=GUIDE_PAGES, name="guide.pdf"):
    rag, db, cfg = rag_tuple
    doc_id, path = save_pdf(make_pdf(pages), cfg.UPLOAD_DIR)
    db.add_document(doc_id, name, path.name, path.stat().st_size, None)
    return doc_id, rag.ingest_pdf(doc_id, name, path)


def test_extraction_keeps_page_numbers(tmp_path):
    p = tmp_path / "x.pdf"
    p.write_bytes(make_pdf(GUIDE_PAGES))
    pages, stats = extract_pages(p)
    assert [x["page"] for x in pages] == [1, 2] and stats["pages"] == 2
    assert "Emergency fund" in pages[1]["text"]


def test_scanned_pdf_reports_ocr_needed(tmp_path):
    p = tmp_path / "scan.pdf"
    p.write_bytes(make_pdf(["", ""]))
    with pytest.raises(ScannedPdfError, match="OCR"):
        extract_pages(p)


def test_upload_validation(tmp_path):
    with pytest.raises(DocumentError, match="not a PDF"):
        validate_upload(Upload("notes.txt", b"hello"), 1000)
    with pytest.raises(DocumentError, match="real PDF"):
        validate_upload(Upload("fake.pdf", b"not really a pdf"), 1000)
    with pytest.raises(DocumentError, match="larger"):
        validate_upload(Upload("big.pdf", b"%PDF-" + b"0" * 2000), 1000)
    with pytest.raises(DocumentError, match="empty"):
        validate_upload(Upload("e.pdf", b""), 1000)
    name, _ = validate_upload(Upload("../../evil name.pdf", b"%PDF-1.4 ok"), 1000)
    assert "/" not in name and ".." not in name


def test_ingest_and_retrieve_returns_right_page(rag):
    r, db, _ = rag
    doc_id, info = _ingest(rag)
    assert info["chunks"] >= 2 and db.get_document(doc_id)["status"] == "ready"
    hits = r.retrieve("emergency fund savings account medical bills")
    assert hits and hits[0]["doc_name"] == "guide.pdf" and hits[0]["page"] == 2
    assert hits[0]["chunk_id"].startswith(doc_id) and 0 <= hits[0]["distance"] <= 0.65


def test_irrelevant_query_returns_nothing(rag):
    _ingest(rag)
    assert rag[0].retrieve("quantum chromodynamics lattice gauge") == []


def test_vectors_persist_across_service_instances(rag):
    r, db, cfg = rag
    _ingest(rag)
    again = RagService(cfg, db, embeddings=FakeEmbeddings())
    assert again.retrieve("emergency fund savings account")


def test_multiple_documents_and_delete(rag):
    r, db, cfg = rag
    a, _ = _ingest(rag, name="a.pdf")
    b, _ = _ingest(rag, pages=["Credit card interest compounding explained for students who borrow money monthly. " * 5], name="b.pdf")
    assert {d["filename"] for d in db.list_documents()} == {"a.pdf", "b.pdf"}
    assert r.delete_document(a, cfg.UPLOAD_DIR) is True
    assert all(h["doc_name"] == "b.pdf" for h in r.retrieve("credit card interest compounding", max_distance=1.5))
    assert r.delete_document(a, cfg.UPLOAD_DIR) is False
    assert not (cfg.UPLOAD_DIR / f"{a}.pdf").exists()


def test_failed_embedding_leaves_nothing_behind(rag):
    r, db, cfg = rag

    class Boom(FakeEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("401 API key not valid")
    r._embeddings, r._store = Boom(), None
    doc_id, path = save_pdf(make_pdf(GUIDE_PAGES), cfg.UPLOAD_DIR)
    db.add_document(doc_id, "x.pdf", path.name, 1, None)
    with pytest.raises(Exception, match="API key"):
        r.ingest_pdf(doc_id, "x.pdf", path)
    assert db.get_document(doc_id)["status"] == "failed"
    r._embeddings, r._store = FakeEmbeddings(), None
    assert r.retrieve("emergency fund") == []
