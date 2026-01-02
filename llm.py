from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.output_parsers import PydanticOutputParser
from schemas import FeedbackAnalysis
from prompt import PROMPT
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

parser = PydanticOutputParser(pydantic_object=FeedbackAnalysis)
prompt = PROMPT.partial(format_instructions=parser.get_format_instructions())
chain = prompt | llm | parser


def analyze_feedback(feedback: str):
    return chain.invoke({"feedback": feedback})
