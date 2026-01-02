from pydantic import BaseModel
from typing import List

class FeedbackRequest(BaseModel):
    feedback: str

class FeedbackAnalysis(BaseModel):
    summary: str
    category: str
    sentiment: str
    suggestions: List[str]
