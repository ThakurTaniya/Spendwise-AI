"""Shared fixtures. Tests run fully offline: a fake LLM and fake embeddings replace Gemini."""
import hashlib
import math
import re
import sys
from pathlib import Path

import pymupdf
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_model  # noqa: E402
from app import create_app  # noqa: E402


class FakeEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embeddings (offline stand-in for Gemini embeddings)."""
    DIM = 256

    def _vec(self, text):
        v = [0.0] * self.DIM
        for tok in re.findall(r"[a-z]{4,}", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    """Records the prompt it receives and returns a scripted reply (or raises)."""
    def __init__(self, reply="Keep an emergency fund [1].", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return AIMessage(content=self.reply)

    @property
    def last_text(self):
        return "\n".join(m.content for m in self.calls[-1])


def make_pdf(pages):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


GUIDE_PAGES = [
    "Student budgeting guide. The fifty thirty twenty rule divides monthly income into needs, wants and savings. "
    "Track every rupee in a notebook or spreadsheet so that spending patterns become visible to you. " * 3,
    "Emergency fund basics. Keep three months of essential expenses inside a separate savings account so that "
    "unexpected medical bills or laptop repairs never force you into expensive debt. " * 3,
]


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    train_model.train(ROOT / "data" / "student_spending.csv", out, verbose=False)
    return out


@pytest.fixture()
def make_app(tmp_path, trained_dir):
    def _make(llm=None, embeddings="fake"):
        overrides = {
            "UPLOAD_DIR": tmp_path / "uploads", "CHROMA_DIR": tmp_path / "chroma", "DB_PATH": tmp_path / "t.db",
            "MODELS_DIR": trained_dir, "GOOGLE_API_KEY": "", "TESTING": True,
        }
        emb = FakeEmbeddings() if embeddings == "fake" else embeddings
        return create_app(overrides, llm=llm, embeddings=emb)
    return _make


@pytest.fixture()
def pdf_bytes():
    return make_pdf
