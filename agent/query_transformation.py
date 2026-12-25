from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agent.prompts import QUERY_TRANSFORM_PROMPT
from pydantic_models.initial_pydantic_models import MedicalQueryPlan


def transform_query(question: str) -> MedicalQueryPlan:
    load_dotenv()
    llm = ChatOpenAI(
        model='qwen-3.6-27b',
        base_url='https://api.siemens.com/llm/v1',
        temperature=0
    )
    query_transformer = QUERY_TRANSFORM_PROMPT | llm.with_structured_output(
        MedicalQueryPlan)

    return MedicalQueryPlan.model_validate(query_transformer.invoke({"question": question}))
