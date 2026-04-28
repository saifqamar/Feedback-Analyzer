from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from schemas import FeedbackAnalysis

# ---------------------------------------------------------------------------
# The parser must be instantiated here so we can extract its format
# instructions and inject them into the prompt.
#
# Why do this in prompt.py rather than llm.py?
# The prompt and the parser are tightly coupled — the prompt tells the LLM
# exactly what JSON shape to produce, and the parser validates that shape.
# Keeping them in the same file makes that coupling explicit and visible.
# ---------------------------------------------------------------------------
parser = PydanticOutputParser(pydantic_object=FeedbackAnalysis)

SYSTEM_TEMPLATE = """You are a feedback analysis engine for a developer dashboard.
Your job is to analyze user feedback and return structured data only.

RULES:
- Summary must be a concise summary about feedback (max 15 words) capturing the main point.
- Sentiment must be exactly one of: positive, neutral, negative (lowercase)
- Categories must be chosen from: bug, performance, feature_request, ui_ux, support, pricing, general
- Each category must include a category name, priority (high/medium/low), and matched_keyword if applicable
- Keywords should be 3-10 meaningful words extracted from the feedback
- Entities are named things: product names, feature names, version numbers, platform names
- text field: write a concise summary of the feedback in max 15 words
- If feedback is sarcastic, base sentiment on the ACTUAL meaning, not the literal words

{format_instructions}"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_TEMPLATE),
    ("human", "{feedback}")
]).partial(
    # .partial() pre-fills the format_instructions variable at import time
    # so llm.py only needs to pass {feedback} when invoking the chain.
    # This means the JSON schema is baked into the prompt once,
    # not regenerated on every single LLM call.
    format_instructions=parser.get_format_instructions()
)