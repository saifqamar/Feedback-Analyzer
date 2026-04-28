from fastapi import FastAPI
from dotenv import load_dotenv

load_dotenv()

from schemas import FeedbackRequest, FeedbackAnalysis
from analyze_feedback import analyze_feedback
from llm import analyze_with_llm

app = FastAPI(title="AI Feedback Analyzer")

@app.post("/analyze-feedback", response_model=FeedbackAnalysis)
def analyze(data: FeedbackRequest):
    return analyze_feedback(data.feedback)


@app.post('/analyze-with-llm', response_model=FeedbackAnalysis)
def analyze_llm(data: FeedbackRequest):
    return analyze_with_llm(data.feedback)