from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from agent.prompts import QUERY_TRANSFORM_PROMPT
from pydantic_models.initial_pydantic_models import MedicalQueryPlan


def create_query_model() -> ChatOpenAI:
    load_dotenv()
    return ChatOpenAI(
        model='qwen-3.6-27b',
        base_url='https://api.siemens.com/llm/v1',
        temperature=0
    )


def build_query_chain(llm: BaseChatModel) -> Runnable:
    return QUERY_TRANSFORM_PROMPT | llm.with_structured_output(MedicalQueryPlan)


def transform_query(question: str, *, chain: Runnable) -> MedicalQueryPlan:
    return MedicalQueryPlan.model_validate(chain.invoke({"question": question}))
