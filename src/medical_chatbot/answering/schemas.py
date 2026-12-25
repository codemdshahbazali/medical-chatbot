from pydantic import BaseModel, Field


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
