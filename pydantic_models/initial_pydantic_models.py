from pydantic import BaseModel, Field


class MedicalQueryPlan(BaseModel):
    clinical_variations: list[str] = Field(
        description="3 variations translating layman terms into formal clinical/medical terminology, drug classes, and anatomical terms."
    )
    step_back_query: str = Field(
        description="1 broader clinical question to retrieve overarching guidelines, contraindications, or diagnostic criteria."
    )


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AnswerResponse(BaseModel):
    answer: str
    source_pages: list[int] = Field(
        description="Pages of the passages given to the model as context."
    )
