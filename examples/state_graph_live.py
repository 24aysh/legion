"""Live review workflow with sentiment routing and diagnosis.

Run manually with sample reviews:
    uv run --env-file .env python examples/state_graph_live.py

Or supply one review:
    uv run --env-file .env python examples/state_graph_live.py "The app keeps crashing"
"""

import sys
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import NotRequired

from legion import END, LLM, START, Message, StateGraph, tool


class SentimentSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentiment: Literal["positive", "negative"] = Field(description="Sentiment of the review")


class DiagnosisSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(
        description="The category of issue mentioned in the review"
    )
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(
        description="The emotional tone expressed by the user"
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description="How urgent or critical the issue appears to be"
    )


class ReviewState(TypedDict):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: NotRequired[dict[str, str]]
    response: str


def structured_format(name: str, schema: type[BaseModel]) -> dict[str, object]:
    """Responses API JSON Schema format, passed through Legion's LLM wrapper."""
    return {
        "format": {
            "type": "json_schema",
            "name": name,
            "schema": schema.model_json_schema(),
            "strict": True,
        }
    }


@tool
def good_feedback() -> str:
    """Return the approved response for a positive customer review."""
    return (
        "Thank you for the kind review! We're glad you enjoyed the app. "
        "Please leave feedback on our website too."
    )


@tool
def bad_feedback() -> str:
    """Return the approved response for a negative customer review."""
    return (
        "We're sorry you had this experience. Please contact our support team "
        "through the app so we can help investigate."
    )


def main() -> None:
    llm = LLM("gpt-6-luna")

    def tool_response(state: ReviewState) -> str:
        diagnosis = state.get("diagnosis")
        prompt = (
            f"Review: {state['review']}\n"
            f"Sentiment: {state['sentiment']}\n"
            f"Diagnosis: {diagnosis if diagnosis is not None else 'not needed'}\n\n"
            "Call exactly one tool to choose the customer response. "
            "Use good_feedback for positive sentiment and bad_feedback for negative sentiment. "
            "Do not write any response text yourself."
        )
        reply = llm.complete(
            [
                Message(
                    role="system",
                    content=(
                        "You must respond only by calling exactly one of the provided tools. "
                        "Do not write text."
                    ),
                ),
                Message(role="user", content=prompt),
            ],
            tools=[good_feedback, bad_feedback],
        )
        call = reply.tool_calls[0]
        selected = {"good_feedback": good_feedback, "bad_feedback": bad_feedback}[call.name]
        print("  tool called:", selected.name)
        return str(selected())

    def find_sentiment(state: ReviewState) -> dict[str, str]:
        print("Node: find_sentiment")
        prompt = f"Classify the sentiment of this review:\n\n{state['review']}"
        reply = llm.complete(
            [Message(role="user", content=prompt)],
            text=structured_format("review_sentiment", SentimentSchema),
        )
        sentiment = SentimentSchema.model_validate_json(reply.content).sentiment
        print("  sentiment:", sentiment)
        return {"sentiment": sentiment}

    def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
        if state["sentiment"] == "positive":
            print("Route: positive_response")
            return "positive_response"
        print("Route: run_diagnosis")
        return "run_diagnosis"

    def positive_response(state: ReviewState) -> dict[str, str]:
        print("Node: positive_response")
        return {"response": tool_response(state)}

    def run_diagnosis(state: ReviewState) -> dict[str, dict[str, str]]:
        print("Node: run_diagnosis")
        prompt = (
            f"Diagnose this negative review:\n\n{state['review']}\n\n"
            "Identify issue_type, tone, and urgency."
        )
        reply = llm.complete(
            [Message(role="user", content=prompt)],
            text=structured_format("review_diagnosis", DiagnosisSchema),
        )
        diagnosis = DiagnosisSchema.model_validate_json(reply.content)
        print("  diagnosis:", diagnosis.model_dump())
        return {"diagnosis": diagnosis.model_dump()}

    def negative_response(state: ReviewState) -> dict[str, str]:
        print("Node: negative_response")
        return {"response": tool_response(state)}

    builder = StateGraph(ReviewState)
    builder.add_node("find_sentiment", find_sentiment)
    builder.add_node("positive_response", positive_response)
    builder.add_node("run_diagnosis", run_diagnosis)
    builder.add_node("negative_response", negative_response)
    builder.add_edge(START, "find_sentiment")
    builder.add_conditional_edges(
        "find_sentiment",
        check_sentiment,
        {
            "positive_response": "positive_response",
            "run_diagnosis": "run_diagnosis",
        },
    )
    builder.add_edge("positive_response", END)
    builder.add_edge("run_diagnosis", "negative_response")
    builder.add_edge("negative_response", END)
    workflow = builder.compile()

    print("Workflow graph:")
    workflow.graph()
    reviews = (
        [
            "The new update is smooth and easy to use. Great job!",
            "The app crashes every time I open my account. I need help urgently.",
        ]
        if len(sys.argv) == 1
        else [" ".join(sys.argv[1:])]
    )
    for review in reviews:
        print("\nReview:", review)
        result = workflow.invoke({"review": review})
        print("Final response:", result["response"])
        print("Final state:", result)


if __name__ == "__main__":
    main()
