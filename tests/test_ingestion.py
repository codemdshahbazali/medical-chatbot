"""Fast tests: no real PDF and no embedding model needed."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import app as app_module
from src.config import CHUNK_SIZE
from src.helper import clean_text, filter_to_minimal_docs, text_split
from store_index import store_embeddings

client = TestClient(app_module.app)


def page(text, number=0):
    return Document(page_content=text, metadata={"source": "data/book.pdf", "page": number})


def test_clean_text_joins_broken_words():
    assert clean_text("physically danger-\nous") == "physically dangerous"


def test_clean_text_removes_page_footers():
    text = (
        "Acne is common.\nGALE ENCYCLOPEDIA OF MEDICINE 2 25\nAcne\n"
        "GEM - 0001 to 0432 - A  10/22/03 1:41 PM  Page 25"
    )
    # No blank line may be left behind: the splitter would cut there
    assert clean_text(text) == "Acne is common.\nAcne"


def test_blank_pages_are_dropped_and_page_number_is_one_based():
    docs = filter_to_minimal_docs([page("  ", 0), page("Acne", 1)])
    assert [d.metadata for d in docs] == [{"source": "book.pdf", "page": 2}]


def test_chunks_respect_size_and_keep_metadata():
    chunks = text_split(filter_to_minimal_docs([page("fever and cough " * 200, 4)]))
    assert len(chunks) > 1
    assert all(len(c.page_content) <= CHUNK_SIZE for c in chunks)
    assert all(c.metadata["page"] == 5 for c in chunks)


def test_missing_and_empty_folders_raise(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        store_embeddings(tmp_path / "nope", tmp_path / "out")
    with pytest.raises(ValueError, match="No PDF"):
        store_embeddings(tmp_path, tmp_path / "out")


def fail_with(error):
    def fake():
        raise error
    return fake


def test_api_success(monkeypatch):
    monkeypatch.setattr(app_module, "store_embeddings", lambda: 42)
    response = client.post("/store-index")
    assert response.status_code == 200
    assert response.json()["chunks_stored"] == 42


def test_api_errors_and_lock_is_released(monkeypatch):
    monkeypatch.setattr(app_module, "store_embeddings", fail_with(ValueError("No PDF files")))
    assert client.post("/store-index").status_code == 422

    monkeypatch.setattr(app_module, "store_embeddings", fail_with(OSError("secret path")))
    response = client.post("/store-index")
    assert response.status_code == 500
    assert "secret path" not in response.text


def test_api_rejects_a_second_run_while_one_is_active():
    with app_module._indexing_lock:
        assert client.post("/store-index").status_code == 409
