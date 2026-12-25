from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from medical_chatbot.prompts import QUERY_TRANSFORM_PROMPT
from medical_chatbot.retrieval.schemas import MedicalQueryPlan


def build_query_chain(llm: BaseChatModel) -> Runnable:
    return QUERY_TRANSFORM_PROMPT | llm.with_structured_output(MedicalQueryPlan)


def transform_query(question: str, *, chain: Runnable) -> MedicalQueryPlan:
    return MedicalQueryPlan.model_validate(chain.invoke({"question": question}))
