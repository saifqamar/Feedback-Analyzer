from fastapi import FastAPI
from dotenv import load_dotenv

load_dotenv()

from schemas import FeedbackRequest, FeedbackAnalysis
from llm import analyze_feedback


app = FastAPI(title="AI Feedback Analyzer")

@app.post("/analyze-feedback", response_model=FeedbackAnalysis)
def analyze(data: FeedbackRequest):
    return analyze_feedback(data.feedback)
