"""Create the SmartShop LangSmith evaluation dataset.

Run from the project root:
    python eval_langsmith_dataset.py

Required environment variables:
    LANGSMITH_API_KEY
    LANGSMITH_PROJECT=smartshop (optional, used for traces)
"""

from dotenv import load_dotenv
from langsmith import Client
from langsmith.schemas import DataType


DATASET_NAME = "smartshop-agent-evaluation"


EXAMPLES = [
    {
        "inputs": {
            "question": "What is the current stock for product SPK0009?",
            "scenario": "existing_product_unique_fact",
        },
        "outputs": {
            "answer": (
                "Product SPK0009 is Audio Pro v93603 by BassLine. "
                "It has 70 units in stock."
            ),
        },
        "metadata": {"scenario": "existing_product_unique_fact"},
    },
    {
        "inputs": {
            "question": "What is the price and stock for product ZZ9999?",
            "scenario": "product_does_not_exist",
        },
        "outputs": {
            "answer": (
                "No product with ID ZZ9999 was found, so its price and stock "
                "are not available."
            ),
        },
        "metadata": {"scenario": "product_does_not_exist"},
    },
    {
        "inputs": {
            "messages": [
                {
                    "role": "user",
                    "content": "I need a best sound quality speaker.",
                },
                {
                    "role": "user",
                    "content": "Which matching options have best user feedback?",
                },
            ],
            "scenario": "conversation_context_retention",
        },
        "outputs": {
            "answer": (
                "The response should retain the context of the user's previous request for a best sound quality speaker. "
                "requirements, then recommend a matching option with best user feedback."
            ),
        },
        "metadata": {"scenario": "conversation_context_retention"},
    },
]


def create_evaluation_dataset() -> None:
    """Create the dataset once and add the examples if it is new."""
    load_dotenv()

    client = Client()

    if client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset '{DATASET_NAME}' already exists. No new examples added.")
        return

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description=(
            "SmartShop agent evaluation examples: existing product lookup, "
            "missing product handling, and conversational context retention."
        ),
        data_type=DataType.kv,
    )

    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    print(f"Created dataset '{DATASET_NAME}' with {len(EXAMPLES)} examples.")


if __name__ == "__main__":
    create_evaluation_dataset()
