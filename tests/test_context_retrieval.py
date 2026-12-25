from langchain_core.documents import Document
from support import make_retrieve

from medical_chatbot.retrieval.schemas import MedicalQueryPlan


def search(query):
    return [Document(page_content="shared"), Document(page_content=query)]


def rerank(question, documents, top_n):
    return list(documents)[:top_n]


def broken_rerank(question, documents, top_n):
    raise RuntimeError("model unavailable")


def plan(question):
    return MedicalQueryPlan(
        clinical_variations=["variation", question], step_back_query="broader"
    )


def broken_transform(question):
    raise TimeoutError("LLM unavailable")


def contents(documents):
    return [doc.page_content for doc in documents]


def test_searches_all_queries_deduplicates_and_reranks_on_original_question():
    questions = []

    def recording_rerank(question, documents, top_n):
        questions.append(question)
        return rerank(question, documents, top_n)

    result = make_retrieve(
        plan, search, recording_rerank, top_n=10)("question")

    assert contents(result) == ["shared", "question", "variation", "broader"]
    assert questions == ["question"]


def test_falls_back_to_original_question_when_transformation_fails():
    retrieve = make_retrieve(broken_transform, search, rerank)

    assert contents(retrieve("question")) == ["shared", "question"]


def test_returns_search_order_when_reranking_fails():
    retrieve = make_retrieve(plan, search, broken_rerank)

    assert contents(retrieve("question", top_n=2)) == ["shared", "question"]


def test_fallbacks_log_only_the_error_type(caplog):
    make_retrieve(broken_transform, search, broken_rerank)("private question")

    assert "TimeoutError" in caplog.text
    assert "RuntimeError" in caplog.text
    for private in ("private question", "unavailable", "shared"):
        assert private not in caplog.text
