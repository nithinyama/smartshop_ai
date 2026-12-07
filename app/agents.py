import logging
import time
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent

from app.rag import llm
from app.tools import (
    get_product_details,
    get_reviews,
    get_store_policies,
    process_user_query,
)

logger = logging.getLogger(__name__)

# Define the shared state structure for sequential workflow sessions
class RecommendationState(TypedDict):
    query: str
    thread_id: str
    recommendation_text: str
    final_report: str
    current_agent: str


rec_memory = MemorySaver()
product_rec_agent = None
review_sum_agent = None
workflow_app = None


def initialize_specialist_agents():
    """Initialize two distinct recommendation and report-writing specialist agents."""
    global product_rec_agent, review_sum_agent

    rec_prompt = (
        """You are a Product Recommendation Specialist for Smart Shop.
            Your ONLY job is to execute ONE or MORE of the following actions depending on the user's query using available tools.
            As a personalized agent, if you remember the user's favorite brands or past price ranges, prioritize recommendations based on that purchase history.

            ### Core Actions:
            1. Search for, verify stock/price, and suggest products matching the user's needs.
            2. Search for, get product reviews, and summarize insights in a concise way.
            3. Perform price/feature comparisons across multiple brands and summarize insights concisely.
            4. Find returns, refunds, and store policies for suggested products and summarize them concisely.

            ### Tool Usage & Restrictions:
            - Use 'process_user_query' to search and 'get_product_details' to retrieve product details.
            - Use 'get_reviews' to fetch feedback and cleanly summarize sentiment, pros, and cons.
            - Use 'get_store_policies' for questions about shipping, returns, warranty, or other rules.
            - Do not look up store policies or reviews directly unless it specifically helps recommend a product.
            - Do not make up any answers outside the context of tools or actions.

            ### Here is the user's query:
            {query}
            """
    )
    product_rec_agent = create_react_agent(
        llm,
        [process_user_query, get_product_details, get_reviews, get_store_policies],
        prompt=rec_prompt,
        checkpointer=rec_memory,
    )

    # 2. Review Summarization Agent
    rev_prompt = (
        """You are a Customer Review Analyst and Report Writer for Smart Shop. Your task is to synthesize product recommendations, reviews, features, and store policies provided by your team into a professional, structured markdown report for the client.

            ### Core Rules:
            1. Base your report strictly on the provided data. Do not make up or hallucinate any details.
            2. Do not include a section header if there is no information available for it.

            ### Response Structure for each product below:

            ---

            ## Recommended Product: [Product Name]
            - **Price:** [Price of the product]
            - **Features:** [Key features of the product]
            - **Store Policies:** [Applicable return, refund, or shipping policies]
            - **Review Summary:** [Concise summary of customer feedback, highlighting sentiment, pros, and cons]
            - **Price Comparison Summary:** [Comparison across multiple brands for this product type]
            - **Feature Comparison Summary:** [Comparison of specifications across multiple brands]

            ---

            ### Conclusion
            [Final recommendations, synthesized thoughts, or next steps for the customer]

            ====== Provided Data ======
            - **User Query:** {query}
            - **Recommendation Agent Details:** {recommendation_text}

            Write a clean, beautiful markdown report. This will be sent directly to the client.
            """
    )

    formatted_rev_prompt = ChatPromptTemplate.from_template(rev_prompt)
    review_sum_agent = formatted_rev_prompt | llm

    logger.info("Specialist agents successfully initialized with the updated prompt!")
    return product_rec_agent, review_sum_agent

# 1. Define the sequential nodes using the updated state flow
def recommendation_node(state: RecommendationState):

    logger.info("--- Node 1: Running Product Recommendation Agent ---")
    thread_id = state.get("thread_id", "shared-workflow-session")
    start_time = time.perf_counter()
    logger.info("Recommendation node started session_id=%s", thread_id)
    state["current_agent"] = "product_rec_agent"

    agent_config = {"configurable": {"thread_id": thread_id}}

    response = product_rec_agent.invoke(
        {"messages": [{"role": "user", "content": state["query"]}]},
        config=agent_config
    )

    text_output = response["messages"][-1].content
    duration = time.perf_counter() - start_time
    logger.info(
        "Recommendation node completed session_id=%s duration=%.2fs output_chars=%d",
        thread_id,
        duration,
        len(text_output),
    )

    return {
        "recommendation_text": text_output
    }


def review_and_report_node(state: RecommendationState):
    logger.info("--- Node 2: Running Review Summarization Agent ---")
    thread_id = state.get("thread_id", "shared-workflow-session")
    start_time = time.perf_counter()
    logger.info("Review node started session_id=%s", thread_id)
    state["current_agent"] = "review_sum_agent"

    # Invoke the chain directly by passing our state dictionary
    response = review_sum_agent.invoke(state)

    duration = time.perf_counter() - start_time
    logger.info(
        "Review node completed session_id=%s duration=%.2fs output_chars=%d",
        thread_id,
        duration,
        len(response.content),
    )
    return {
        "final_report": response.content
    }

# 2. Construct and compile the Sequential StateGraph
extended_workflow = StateGraph(RecommendationState)
extended_workflow.add_node("recommendation", recommendation_node)
extended_workflow.add_node("review", review_and_report_node)

extended_workflow.add_edge(START, "recommendation")
extended_workflow.add_edge("recommendation", "review")
extended_workflow.add_edge("review", END)

# ---------------------------------------------------
# Compile the graph
# ---------------------------------------------------
app = extended_workflow.compile()

logger.info("✅ LangGraph workflow compiled!")
logger.info(f"📊 Graph nodes: {list(app.get_graph().nodes.keys())}")
logger.info("🔗 Execution order: START → recommendation → review → END")

# Initialize the specialist agents with an initial blank state structure
product_rec_agent, review_sum_agent = initialize_specialist_agents()

def run_query(query: str, session_id: str) -> str:
    start_time = time.perf_counter()
    logger.info(
        "LangGraph pipeline started session_id=%s query_length=%d",
        session_id,
        len(query),
    )

    # Initial state — only the input field is filled
    initial_state = {
        "query": query,
        "thread_id": session_id,
        "recommendation_text": "",
        "final_report": "",
        "current_agent": "starting"
    }

    try:
        final_state = app.invoke(initial_state)
    except Exception as exc:
        duration = time.perf_counter() - start_time
        logger.exception(
            "LangGraph pipeline failed session_id=%s duration=%.2fs",
            session_id,
            duration,
        )
        raise

    duration = time.perf_counter() - start_time
    final_report = final_state.get("final_report", "")
    logger.info(
        "LangGraph pipeline completed session_id=%s duration=%.2fs output_chars=%d",
        session_id,
        duration,
        len(final_report),
    )

    return final_report