from langchain_google_genai import ChatGoogleGenerativeAI
from prompt import PROMPT, parser
import time

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.2
)

# Parser is imported from prompt.py — both prompt and parser must
# agree on the same schema. Keeping them together prevents them
# from drifting out of sync if the schema changes.
chain = PROMPT | llm | parser

_FALLBACK_RESULT = {
    "sentiment": "unknown",
    "keywords": [],
    "entities": [],
    "categories": [
        {"category": "general", "priority": "low", "matched_keyword": None}
    ]
}


def analyze_with_llm(feedback: str) -> dict:
    """
    Calls the LLM chain and returns a plain dict.
    Pydantic validates the structure during parsing,
    then .model_dump() converts it to a dict for the pipeline.
    """
    try:
        t1 = time.perf_counter()
        rsp = chain.invoke({"feedback": feedback})
        t2 = time.perf_counter()
        print(f"[llm] Analysis completed in {t2 - t1:.2f}s")
        return rsp.model_dump()

    except Exception as e:
        print(f"[llm] LLM call failed: {e}")
        return _FALLBACK_RESULT