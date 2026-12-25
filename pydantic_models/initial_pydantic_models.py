from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StoredChunk(BaseModel):
    page_content: str
    metadata: dict[str, Any]


class MedicalQueryPlan(BaseModel):
    clinical_variations: list[str] = Field(
        description="3 variations translating layman terms into formal clinical/medical terminology, drug classes, and anatomical terms."
    )
    step_back_query: str = Field(
        description="1 broader clinical question to retrieve overarching guidelines, contraindications, or diagnostic criteria."
    )


class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1000)


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1000)
    top_n: int | None = Field(default=None, ge=1, le=20)


class SourcePage(BaseModel):
    file: str
    page: int


class Passage(BaseModel):
    file: str
    page: int | None
    text: str


class AnswerResponse(BaseModel):
    answer: str
    source_pages: list[SourcePage] = Field(
        description="Pages of the passages given to the model as context."
    )
