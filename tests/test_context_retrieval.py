from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from agent.context_retrieval import ContextRetriever
from pydantic_models.initial_pydantic_models import MedicalQueryPlan


class FakeRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager):
        return [Document(page_content="shared"), Document(page_content=query)]


class FakeReranker:
    def __init__(self, fail=False):
        self.fail = fail
        self.question = None

    def rerank(self, question, documents, top_n):
        if self.fail:
            raise RuntimeError("model unavailable")
        self.question = question
        return list(documents)[:top_n]


def plan(question):
    return MedicalQueryPlan(
        clinical_variations=["variation", question], step_back_query="broader"
    )


def broken_transform(question):
    raise TimeoutError("LLM unavailable")


def contents(documents):
    return [doc.page_content for doc in documents]


def test_searches_all_queries_deduplicates_and_reranks_on_original_question():
    reranker = FakeReranker()
    pipeline = ContextRetriever(plan, FakeRetriever(), reranker, top_n=10)

    result = pipeline.retrieve("question")

    assert contents(result) == ["shared", "question", "variation", "broader"]
    assert reranker.question == "question"


def test_falls_back_to_original_question_when_transformation_fails():
    pipeline = ContextRetriever(broken_transform, FakeRetriever(), FakeReranker())

    assert contents(pipeline.retrieve("question")) == ["shared", "question"]


def test_returns_search_order_when_reranking_fails():
    pipeline = ContextRetriever(plan, FakeRetriever(), FakeReranker(fail=True))

    assert contents(pipeline.retrieve("question", top_n=2)) == ["shared", "question"]
