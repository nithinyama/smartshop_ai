import logging
import time
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from langsmith import traceable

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
    """State passed between LangGraph recommendation and review nodes."""

    query: str
    thread_id: str
    recommendation_text: str
    final_report: str
    current_agent: str
    retry_count: int
    review_status: str
    review_feedback: str
    conversation_summary: str


rec_memory = MemorySaver()
conversation_history: dict[str, list[dict[str, str]]] = {}
conversation_summaries: dict[str, str] = {}
MAX_CONTEXT_MESSAGES = 20
RECENT_CONTEXT_MESSAGES = 5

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
            3. If no relevant product is found, do not use the `Recommended Product` section.
            4. Never use placeholders such as `N/A`, `None`, or `Not available` for product fields when no product is found.
            5. For a no-match query, return a short clear `## Conclusion` explaining that no matching product was found and what the user can do next.

            ### Response Structure
            For each recommended product, use this compact format:

            ## Recommended Product: [Product Name]
            - **Brand:** [Brand]
            - **Price:** [Price]
            - **Features:** [Key features of the product]
            - **Stock:** [Include only when available and relevant]
            - **Review Summary:** [Concise summary of customer feedback, highlighting sentiment, including pros or cons when available]
            - **Store Policies:** [Include only when relevant to the user's question]

            Do not repeat comparison information under each product. If the user asks for a comparison or you recommend multiple products, add one `## Comparison` section after the product summaries. Use one Markdown table for the relevant comparison, with a header row, a separator row, and one product per row. Put every table row on its own line. Do not create a comparison table when recommending only one product. Keep the report concise and easy to scan.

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

def prepare_conversation_context(thread_id: str, query: str) -> str:
    """Append the current question and summarize older exchanges when the history limit is reached."""
    global rec_memory

    history = conversation_history.setdefault(thread_id, [])
    history.append({"role": "user", "content": query})

    if len(history) > MAX_CONTEXT_MESSAGES:
        older_history = history[:-RECENT_CONTEXT_MESSAGES]
        conversation_history[thread_id] = history[-RECENT_CONTEXT_MESSAGES:]

        existing_summary = conversation_summaries.get(thread_id, "")
        transcript = "\n".join(
            f"{message['role'].upper()}: {message['content']}"
            for message in older_history
        )
        summary_prompt = (
            "Summarize this SmartShop conversation for future product recommendations. "
            "Preserve the user's budget, brands, categories, features, constraints, "
            "price range, preferred products, rejected products, and any purchase history. "
            "Remove repetition and omit unrelated detail.\n\n"
            f"Existing summary:\n{existing_summary or 'None'}\n\n"
            f"Older conversation:\n{transcript}"
        )

        try:
            response = llm.invoke(summary_prompt)
            conversation_summaries[thread_id] = str(response.content).strip()
            logger.info(
                "Conversation summarized session_id=%s retained_history=%d summary_chars=%d",
                thread_id,
                RECENT_CONTEXT_MESSAGES,
                len(conversation_summaries[thread_id]),
            )

            # Discard the oversized agent checkpointer history after injecting the summary.
            rec_memory = MemorySaver()
            initialize_specialist_agents()
        except Exception as exc:
            logger.exception(
                "Conversation summarization failed; retaining recent history for session_id=%s",
                thread_id,
            )

    return conversation_summaries.get(thread_id, "")


def record_assistant_response(thread_id: str, response: str) -> None:
    """Keep the most recent assistant response alongside the bounded conversation history."""
    history = conversation_history.setdefault(thread_id, [])
    history.append({"role": "assistant", "content": response[:4000]})


# 1. Define the sequential nodes using the updated state flow
def recommendation_node(state: RecommendationState):
    """Collect product evidence using the recommendation specialist agent."""

    logger.info("--- Node 1: Running Product Recommendation Agent ---")
    thread_id = state.get("thread_id", "shared-workflow-session")
    start_time = time.perf_counter()
    logger.info("Recommendation node started session_id=%s", thread_id)

    retry_count = state.get("retry_count", 0)
    review_feedback = state.get("review_feedback", "")

    recommendation_query = state["query"]
    conversation_summary = state.get("conversation_summary", "")
    if conversation_summary:
        recommendation_query = (
            f"Previous conversation summary:\n{conversation_summary}\n\n"
            f"Current user question:\n{recommendation_query}"
        )

    if review_feedback:
        recommendation_query = (
            f"{state['query']}\n\n"
            f"The previous report was incomplete. Improve the recommendation data: "
            f"{review_feedback}"
        )

    agent_config = {"configurable": {"thread_id": thread_id}}

    response = product_rec_agent.invoke(
        {"messages": [{"role": "user", "content": recommendation_query}]},
        config=agent_config
    )

    text_output = response["messages"][-1].content
    duration = time.perf_counter() - start_time
    logger.info(
        "Recommendation node completed session_id=%s retry=%d duration=%.2fs output_chars=%d",
        thread_id,
        retry_count,
        duration,
        len(text_output),
    )

    return {
        "recommendation_text": text_output,
        "current_agent": "product_rec_agent",
    }


def assess_report(report: str) -> tuple[str, str]:
    """Apply a lightweight quality check before finalizing a report."""
    normalized = report.lower()

    no_match_markers = (
        "no specific product",
        "no matching product",
        "no relevant product",
        "product not found",
        "could not find",
        "does not relate",
        "doesn't relate",
        "does not match",
    )
    is_no_match = any(marker in normalized for marker in no_match_markers)

    if is_no_match:
        if "conclusion" not in normalized:
            return "needs_improvement", "Add a conclusion explaining that no matching product was found."
        if "**brand:** n/a" in normalized or "**price:** n/a" in normalized:
            return "needs_improvement", "Remove placeholder product fields when no product matches."
        if "n/a" in normalized:
            return "needs_improvement", "Remove N/A placeholders from the no-match response."
        return "satisfied", "The report clearly states that no matching product was found."

    if len(report.strip()) < 250:
        return "needs_improvement", "The report is too short and may be missing useful details."

    missing_sections = []
    if "recommended product" not in normalized:
        missing_sections.append("a recommended product")
    if "conclusion" not in normalized:
        missing_sections.append("a conclusion")

    if missing_sections:
        return "needs_improvement", "Add " + " and ".join(missing_sections) + "."

    failure_markers = (
        "no context available",
        "unable to recommend",
        "cannot make a recommendation",
    )
    if any(marker in normalized for marker in failure_markers):
        return "needs_improvement", "Retrieve more product evidence and provide a usable recommendation."

    return "satisfied", "The report contains a recommendation and conclusion."


def review_and_report_node(state: RecommendationState):
    """Build the final report and record its quality assessment."""

    logger.info("--- Node 2: Running Review Summarization Agent ---")
    thread_id = state.get("thread_id", "shared-workflow-session")
    start_time = time.perf_counter()
    logger.info("Review node started session_id=%s", thread_id)

    response = review_sum_agent.invoke(state)
    report = str(response.content)

    review_status, review_feedback = assess_report(report)
    retry_count = state.get("retry_count", 0)
    if review_status == "needs_improvement":
        retry_count += 1

    # Record the assistant's report response for potential future reference
    record_assistant_response(thread_id, report)

    duration = time.perf_counter() - start_time
    logger.info(
        "Review node completed session_id=%s status=%s retry=%d duration=%.2fs output_chars=%d",
        thread_id,
        review_status,
        retry_count,
        duration,
        len(report),
    )

    return {
        "final_report": report,
        "current_agent": "review_sum_agent",
        "retry_count": retry_count,
        "review_status": review_status,
        "review_feedback": review_feedback,
    }


def route_after_review(state: RecommendationState) -> str:
    """Send unsatisfactory reports back to the recommendation agent."""
    max_retries = 2

    if state.get("review_status") == "satisfied":
        return "end"

    if state.get("retry_count", 0) <= max_retries:
        logger.info(
            "Handoff to recommendation agent session_id=%s retry=%d feedback=%s",
            state.get("thread_id", "shared-workflow-session"),
            state.get("retry_count", 0),
            state.get("review_feedback", ""),
        )
        return "recommendation"

    return "end"

# 2. Construct and compile the Sequential StateGraph
extended_workflow = StateGraph(RecommendationState)
extended_workflow.add_node("recommendation", recommendation_node)
extended_workflow.add_node("review", review_and_report_node)

extended_workflow.add_edge(START, "recommendation")
extended_workflow.add_edge("recommendation", "review")
extended_workflow.add_conditional_edges(
    "review",
    route_after_review,
    {
        "recommendation": "recommendation",
        "end": END,
    },
)

# ---------------------------------------------------
# Compile the graph
# ---------------------------------------------------
app = extended_workflow.compile()

logger.info("✅ LangGraph workflow compiled!")
logger.info(f"📊 Graph nodes: {list(app.get_graph().nodes.keys())}")
mermaid_workflow = app.get_graph().draw_mermaid()
logger.info("🔗 LangGraph Mermaid workflow:\n%s", mermaid_workflow)

# Initialize the specialist agents with an initial blank state structure
product_rec_agent, review_sum_agent = initialize_specialist_agents()


@traceable(name="smartshop.run_query", run_type="chain")
def run_query(query: str, session_id: str) -> str:
    """Execute the complete SmartShop workflow for one user query."""
    
    logger.info("-"*30)
    logger.info("🤖 MULTI-AGENT SYSTEM: Starting pipeline...")
    logger.info("-"*30)

    start_time = time.perf_counter()
    logger.info(
        "LangGraph workflow started session_id=%s query_length=%d",
        session_id,
        len(query),
    )

    # Prepare and inject the conversation context summary for returning users
    conversation_summary = prepare_conversation_context(session_id, query)

    # Initial state — only the input field is filled
    initial_state = {
        "query": query,
        "thread_id": session_id,
        "recommendation_text": "",
        "final_report": "",
        "current_agent": "starting",
        "retry_count": 0,
        "review_status": "pending",
        "review_feedback": "",
        "conversation_summary": conversation_summary,
    }

    try:
        final_state = app.invoke(initial_state)
    except Exception as exc:
        duration = time.perf_counter() - start_time
        logger.exception(
            "LangGraph workflow failed session_id=%s duration=%.2fs",
            session_id,
            duration,
        )
        raise

    duration = time.perf_counter() - start_time
    final_report = final_state.get("final_report", "")
    logger.info(
        "LangGraph workflow completed session_id=%s duration=%.2fs output_chars=%d",
        session_id,
        duration,
        len(final_report),
    )
    logger.info("-"*30)
    logger.info("✅ MULTI-AGENT PIPELINE COMPLETE!")
    logger.info("-"*30)

    record_assistant_response(session_id, final_report)
    
    return final_report