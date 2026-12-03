import logging
from collections import defaultdict
from typing import List
from langchain_core.tools import tool
from app.db import load_products, load_reviews, load_store_policies
from app.rag import rag_chain

logger = logging.getLogger(__name__)


@tool
def process_user_query(user_question: str) -> str:
    """
    Processes a user query about product recommendations using the RAG chain.
    Input should be a string question about shopping products, e.g., 'Suggest best shoes for hiking.'
    Returns the LLM's product recommendation based on store's reviews, inventory & policies. Return the response as a string.
    """
    logger.info(f"process_user_query tool invoked for user's query : {user_question}")
    # Invoke our pre-configured RAG chain
    response = rag_chain.invoke(user_question)
    return response


@tool
def get_product_details(product_ids: List[str]) -> str:
    """
    Retrieves full details for one or more specific products from the database using their product IDs.
    Input should be a list of product ID strings (e.g. ['SP0001', 'SP0002']).
    Returns a formatted string containing the names, brand, category, price, stock, and descriptions of the requested products.
    """
    logger.info(f"get_product_details tool invoked for product ids : {product_ids}")
    try:
        products = load_products(product_ids)
        if not products:
            return f"No products found for IDs: {product_ids}"

        details_list = []
        for p in products:
            price_text = f"${p.price:.2f}" if p.price is not None else "N/A"
            details = (
                f"Product ID: {p.id}\n"
                f"Name: {p.name}\n"
                f"Brand: {p.brand}\n"
                f"Category: {p.category}\n"
                f"Price: {price_text}\n"
                f"Description: {p.description or 'No description available'}\n"
                f"Stock: {p.stock or 0} units\n"
                f"Rating: {p.rating or 'No rating'} / 5.0\n"
            )
            details_list.append(details)

        return "\n---\n".join(details_list)
    except Exception as e:
        return f"Error retrieving product details: {str(e)}"


@tool
def get_reviews(product_ids: List[str]) -> str:
    """
    Retrieves customer reviews for one or more specific products using their product IDs.
    Input should be a list of product ID strings (e.g. ['SP0001', 'SP0002']).
    Returns a formatted string containing matching customer reviews grouped by product ID.
    """
    logger.info(f"get_reviews tool invoked for product ids : {product_ids}")
    try:
        reviews = load_reviews(product_ids)
        if not reviews:
            return f"No reviews found for product IDs: {product_ids}"

        # Group reviews by product ID
        grouped_reviews = defaultdict(list)
        for r in reviews:
            grouped_reviews[r.product_id].append(r)

        formatted_output = []
        for prod_id, prod_reviews in grouped_reviews.items():
            section = [f"=== Reviews for Product ID: {prod_id} ==="]
            for i, r in enumerate(prod_reviews, start=1):
                review_detail = (
                    f"  {i}. Rating: {r.rating or 'N/A'} Stars\n"
                    f"     Review: {r.text or 'No written feedback'}\n"
                    f"     Date: {r.date or 'N/A'}"
                )
                section.append(review_detail)
            formatted_output.append("\n".join(section))

        return "\n\n---\n\n".join(formatted_output)
    except Exception as e:
        return f"Error retrieving reviews: {str(e)}"


@tool
def get_store_policies() -> str:
    """
    Retrieves all available store policies, details, conditions, and timeframes.
    Returns a formatted string containing all store policies.
    """
    logger.info("get_store_policies tool invoked...")
    try:
        policies = load_store_policies()
        if not policies:
            return "No store policies found in the database."

        policy_list = []
        for p in policies:
            timeframe_str = f"{p.timeframe} days" if p.timeframe and p.timeframe > 0 else "N/A or immediate"
            policy_detail = (
                f"Policy Type: {p.policy_type}\n"
                f"Description: {p.description or 'No description'}\n"
                f"Conditions: {p.conditions or 'No specific conditions'}\n"
                f"Timeframe: {timeframe_str}\n"
            )
            policy_list.append(policy_detail)

        return "\n---\n".join(policy_list)
    except Exception as e:
        return f"Error retrieving store policies: {str(e)}"