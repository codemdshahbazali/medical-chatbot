from pydantic import BaseModel
from typing import List



class UserQuestion(BaseModel):
    query: str

class MedicalMultiQuery(BaseModel):
    query: List[str]

    