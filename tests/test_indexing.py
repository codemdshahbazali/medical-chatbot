import hashlib

import pytest
from langchain_core.documents import Document
from support import (
    build_indexes,
    doc,
    hybrid_search,
    load_pages,
    round_trip_chunks,
    split_pages,
    stored_vectors,
    tokenize,
    use_local_indexes,
    write_pdf,
)


@pytest.fixture(autouse=True)
def local_indexes(monkeypatch, tmp_path):
    use_local_indexes(monkeypatch, tmp_path)


def test_tokenizer_keeps_dosages_and_hyphenated_terms():
    assert tokenize("Take 500mg of Beta-Blocker, daily.") == [
        "take", "500mg", "of", "beta-blocker", "daily",
    ]


def test_loads_one_document_per_page_with_relative_source(tmp_path):
    write_pdf(tmp_path / "data" / "book.pdf", ["Asthma", "Anemia"])

    pages = load_pages(tmp_path)

    assert [page.page_content.strip() for page in pages] == ["Asthma", "Anemia"]
    assert [page.metadata["page"] for page in pages] == [0, 1]
    assert {page.metadata["source"].replace("\\", "/") for page in pages} == {
        "data/book.pdf"
    }


def test_missing_data_folder_gives_no_documents(tmp_path):
    assert load_pages(tmp_path / "missing") == []


def test_splits_into_overlapping_chunks_with_page_numbers():
    text = " ".join(f"word{i:04d}" for i in range(300))

    chunks = split_pages([Document(page_content=text, metadata={"page": 4})])

    assert len(chunks) == 4
    assert all(len(chunk.page_content) <= 1000 for chunk in chunks)
    assert {chunk.metadata["page_number"] for chunk in chunks} == {5}
    first, second = chunks[0].page_content, chunks[1].page_content
    overlap = second[: second.index(first[-8:]) + 8]
    assert first.endswith(overlap)
    assert 150 < len(overlap) <= 200


def test_chunks_survive_saving_and_loading(tmp_path):
    # U+2028 and U+0085 count as line breaks for str.splitlines
    chunks = [doc("µg\nline\r\ntwo"), doc("separator\u2028and\u0085next", 2)]

    assert round_trip_chunks(chunks, tmp_path / "new" / "chunks.jsonl") == chunks


def test_chunk_ids_are_stable():
    build_indexes([doc("first", 1), doc("second", 3)])

    expected = {
        hashlib.sha256(key.encode()).hexdigest()
        for key in ("data\\a.pdf|0|0|first", "data\\a.pdf|2|1|second")
    }
    assert set(stored_vectors()["ids"]) == expected


def test_hybrid_search_ranks_a_match_in_both_indexes_first():
    texts = ["asthma inhaler", "anemia iron", "fracture cast", "migraine triptan"]
    build_indexes([doc(text, page) for page, text in enumerate(texts, start=1)])

    results = hybrid_search("fracture cast")

    assert results[0].page_content == "fracture cast"
    assert results[0].metadata["page_number"] == 3
    assert sorted(result.page_content for result in results) == sorted(texts)


def test_search_returns_up_to_ten_results_per_index():
    build_indexes([doc(f"term{i}", i + 1) for i in range(30)])

    assert 10 <= len(hybrid_search("term1")) <= 20
