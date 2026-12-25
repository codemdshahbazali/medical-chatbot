from pydantic import BaseModel, Field


class MedicalQueryPlan(BaseModel):
    clinical_variations: list[str] = Field(
        description="3 variations translating layman terms into formal clinical/medical terminology, drug classes, and anatomical terms."
    )
    step_back_query: str = Field(
        description="1 broader clinical question to retrieve overarching guidelines, contraindications, or diagnostic criteria."
    )
