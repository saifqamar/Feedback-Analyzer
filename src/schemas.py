from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class FeedbackRequest(BaseModel):
    feedback: str


class Category(BaseModel):
    # FIXED: 'category' field was commented out.
    # Without this, Pydantic silently dropped the category name on every
    # analysis result — you'd know a bug was 'high priority' but never
    # know it was categorized as 'bug'. Silent data loss.
    category: str = Field(description="Category name (e.g. bug, ui_ux, performance, feature_request)")
    confidence: Optional[float] = Field(None, description="Confidence score (0.0 to 1.0)")
    priority: Optional[str] = Field(None, description="Urgency level: high, medium, or low")
    matched_keyword: Optional[str] = Field(None, description="The specific word that triggered this category")


class FeedbackAnalysis(BaseModel):
    # FIXED: Split into two fields.
    # 'text' = the original raw feedback, always preserved.
    # 'summary' = optional LLM-generated condensed version.
    # These are different things and must not share a field.
    # The rules path has no LLM to generate summaries, so summary is Optional.
    text: str = Field(description="The original raw feedback text")
    summary: Optional[str] = Field(None, description="A concise LLM-generated summary (max 15 words). Only present on LLM-routed feedback.")

    # FIXED: Standardized to lowercase across the entire pipeline.
    # Rules path (analyzer.py) already returns lowercase.
    # LLM prompt must also be updated to return lowercase.
    # Enforcing one casing means your dashboard queries never need
    # to handle both 'Positive' and 'positive' as separate values.
    sentiment: str = Field(description="One of: positive, neutral, negative")

    keywords: List[str] = Field(description="List of important keywords extracted from the feedback")
    entities: List[Dict[str, Any]] = Field(description="List of extracted named entities as dicts")
    categories: List[Category] = Field(description="List of applicable categories with priority and confidence")

    # Pipeline metadata — not from LLM, injected by analyzer.py
    routed_via: Optional[str] = Field(None, description="Processing path taken: 'rules' or 'llm'")
    route_reason: Optional[str] = Field(None, description="Why this route was chosen: 'llm_danger', 'llm_sarcasm', 'llm_uncertain', 'rules'")
    irony_score: Optional[float] = Field(None, description="Raw irony probability from RoBERTa (0.0 to 1.0)")
    is_ironic: Optional[bool] = Field(None, description="True if feedback is likely ironic or sarcastic")