"""RAG chain for SmartShop product questions."""

import logging
import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from app.retriever import retriever

load_dotenv()

logger = logging.getLogger(__name__)
rag_chain = None
prompt = None
llm = None


def create_assistant_prompt_template() -> ChatPromptTemplate:
    """Create the SmartShop customer-support prompt."""
    global prompt

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an intelligent retail customer support assistant for SmartShop. "
            "Answer strictly from the supplied context. If product, policy, or review "
            "information is absent, state that it is not available. Never invent facts, "
            "prices, policies, or reviews."
        )),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ])
    logger.info("SmartShop prompt template created successfully.")
    return prompt


def initialize_llm() -> ChatOpenAI:
    """Create the configured OpenAI chat model."""
    global llm

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=0.2,
        api_key=api_key,
    )
    logger.info("ChatOpenAI model initialized.")
    return llm


def initialize_rag_chain():
    """Construct the retrieval, prompt, model, and parser pipeline."""
    global rag_chain

    prompt_template = create_assistant_prompt_template()
    chat_model = initialize_llm()
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt_template
        | chat_model
        | StrOutputParser()
    )

    logger.info("RAG chain initialized successfully.")
    return rag_chain

# Initialize and run immediately
llm = initialize_llm()

# Initialize and run immediately
rag_chain = initialize_rag_chain()