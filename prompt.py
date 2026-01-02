from langchain_core.prompts import ChatPromptTemplate



PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You analyze user feedback for a support system.

        STRICT RULES:
        - Summary: ONE sentence, maximum 15 words
        - Category: exactly one of [Bug, Feature Request, UX, Performance, Pricing, Other]
        - Sentiment: exactly one of [Positive, Neutral, Negative]
        - Suggestions: 1–3 short, actionable points
        - No emojis, no filler, no explanations

        Return ONLY valid JSON that matches the schema.
        {format_instructions}
        """
    ),
    ("human", "{feedback}")
])