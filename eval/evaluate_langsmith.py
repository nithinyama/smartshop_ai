"""Run the SmartShop LangSmith evaluation using GPT-4o-mini.

Run from the project root:
    python eval/evaluate_langsmith.py
"""

import os
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langsmith import Client

from app.agents import run_query


DATASET_NAME = "smartshop-agent-evaluation"
EXPERIMENT_PREFIX = "smartshop-gpt-4o-mini"


def target(inputs: dict) -> dict:
    """Run one dataset example through the SmartShop multi-agent workflow."""
    session_id = f"langsmith-eval-{uuid.uuid4()}"

    messages = inputs.get("messages")
    if messages:
        final_answer = ""
        for message in messages:
            if message.get("role") == "user":
                final_answer = run_query(message["content"], session_id)
        return {"answer": final_answer}

    question = inputs.get("question", "")
    return {"answer": run_query(question, session_id)}


def scenario_evaluator(run, example) -> dict:
    """Check scenario-specific facts and context requirements."""
    answer = str((run.outputs or {}).get("answer", ""))
    normalized = answer.lower()
    scenario = (example.metadata or {}).get("scenario", "")

    if scenario == "existing_product_unique_fact":
        passed = (
            "70" in normalized
            and "audio pro v93603" in normalized
        )
    elif scenario == "product_does_not_exist":
        passed = (
            "zz9999" in normalized
            and any(marker in normalized for marker in (
                "no product",
                "not found",
                "no matching",
            ))
        )
    elif scenario == "conversation_context_retention":
        passed = (
            "speaker" in normalized
            and "138" in normalized
            and "177.05" in normalized
            and "bass boost v77162" in normalized
        )
    else:
        passed = bool(answer.strip())

    return {"key": "scenario_passed", "score": 1 if passed else 0}


def gpt_quality_evaluator(run, example) -> dict:
    """Use GPT-4o-mini to judge relevance and factual grounding."""
    answer = str((run.outputs or {}).get("answer", ""))
    reference = str((example.outputs or {}).get("answer", ""))
    scenario = (example.metadata or {}).get("scenario", "")

    judge = ChatOpenAI(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    prompt = (
        "Evaluate the SmartShop AI response.\n"
        f"Scenario metadata: {scenario}\n"
        f"Dataset inputs: {example.inputs}\n"
        f"Reference answer: {reference}\n"
        f"Actual answer: {answer}\n\n"
        "Score 1 only if the response is relevant, factual, and satisfies the scenario. "
        "Score 0 if it invents facts, does not handle a missing product, or ignores conversation context. "
        "Return only 0 or 1."
    )

    judge_answer = str(judge.invoke(prompt).content).strip()
    score = 1 if judge_answer.startswith("1") else 0
    return {"key": "gpt_4o_mini_quality", "score": score}


def main() -> None:
    load_dotenv()

    client = Client()
    client.evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[scenario_evaluator, gpt_quality_evaluator],
        experiment_prefix=EXPERIMENT_PREFIX,
        description=(
            "SmartShop evaluation for existing-product lookup, missing-product "
            "handling, and conversational context retention."
        ),
        metadata={
            "dataset": DATASET_NAME,
            "model": os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            "judge_model": "gpt-4o-mini",
            "agent": "SmartShop multi-agent workflow",
            "scenarios": [
                "existing_product_unique_fact",
                "product_does_not_exist",
                "conversation_context_retention",
            ],
        },
        max_concurrency=1,
        num_repetitions=1,
        blocking=True,
    )


if __name__ == "__main__":
    main()
