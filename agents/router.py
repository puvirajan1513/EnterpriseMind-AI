import os

from groq import Groq
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Literal

load_dotenv()


class RouteDecision(BaseModel):
    route: Literal["document", "sql", "hybrid"]


def route_question(question: str) -> str:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    response = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL"),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an enterprise AI query router. "
                    "Classify the user's question into exactly "
                    "one category:\n"
                    "document: requires information from PDFs.\n"
                    "sql: requires structured database information.\n"
                    "hybrid: requires both PDFs and database information.\n"
                    "Return only one word: document, sql, or hybrid."
                )
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0
    )

    result = response.choices[0].message.content.strip().lower()

    # Validate the model output rather than blindly trusting it.
    decision = RouteDecision(route=result)

    return decision.route