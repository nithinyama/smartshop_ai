from typing import List
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import text
import logging
from app.models import Product, Review, StorePolicy
from app.db_session import get_db_session

logger = logging.getLogger(__name__)


def load_products(product_ids: List[str]) -> List[Product]:
    """Queries products from the database by a list of product IDs and returns validated Product Pydantic models."""
    try:
        if not product_ids:
            return []

        # Use our new transaction-safe context manager
        with get_db_session() as session:
            logger.info(f"--- Querying and Validating Products for IDs: {product_ids} ---")
            product_results = session.execute(
                text("SELECT * FROM products WHERE id IN :ids;"),
                {"ids": tuple(product_ids)}
            ).mappings().all()

            validated_products = []
            for row in product_results:
                product = Product(
                    id=str(row.get('id') or ''),
                    name=row.get('name'),
                    brand=row.get('brand'),
                    category=row.get('category'),
                    price=float(row.get('price')) if row.get('price') is not None else None,
                    description=row.get('description'),
                    stock=int(row.get('stock')) if row.get('stock') is not None else None,
                    rating=float(row.get('rating')) if row.get('rating') is not None else None
                )
                validated_products.append(product)
                logger.info(f"Validated Product: {product.name} (Price: ${product.price})")
            return validated_products
    except SQLAlchemyError as e:
        logger.error(f"Database operation failed in load_products: {e}")
        raise

def load_reviews(product_ids: List[str]) -> List[Review]:
    """Queries reviews from the database and returns validated Review Pydantic models."""
    try:
        # Use our new transaction-safe context manager
        with get_db_session() as session:
            logger.info(f"\n--- Querying and Validating Reviews for Product IDs: {product_ids} ---")
            review_results = session.execute(
                text("SELECT * FROM reviews WHERE product_id IN :ids;"),
                {"ids": tuple(product_ids)}
            ).mappings().all()

            validated_reviews = []
            for row in review_results:
                review = Review(
                    product_id=str(row.get('product_id') or ''),
                    rating=float(row.get('rating')) if row.get('rating') is not None else None,
                    text=row.get('text'),
                    date=str(row.get('date') or '')
                )
                validated_reviews.append(review)
                logger.info(f"Validated Review for Product {review.product_id}: {review.rating} Stars")
            return validated_reviews
    except SQLAlchemyError as e:
        logger.error(f"Database operation failed in load_reviews: {e}")
        raise

def load_store_policies() -> List[StorePolicy]:
    """Queries all store policies from the database and returns validated StorePolicy Pydantic models."""
    try:
        # Use our new transaction-safe context manager
        with get_db_session() as session:
            logger.info("\n--- Querying and Validating All Store Policies ---")
            policy_results = session.execute(
                text("SELECT * FROM store_policies;")
            ).mappings().all()

            validated_policies = []
            for row in policy_results:
                policy = StorePolicy(
                    policy_type=row.get('policy_type'),
                    description=row.get('description'),
                    conditions=row.get('conditions'),
                    timeframe=int(row.get('timeframe')) if row.get('timeframe') is not None else None
                )
                validated_policies.append(policy)
                logger.info(f"Validated Policy: {policy.policy_type} ({policy.timeframe} days timeframe)")
            return validated_policies
    except SQLAlchemyError as e:
        logger.error(f"Database operation failed in load_store_policies: {e}")
        raise

def load_all_products() -> List[Product]:
    """Queries all products from the database and returns them as validated Product Pydantic models."""
    try:
        with get_db_session() as session:
            logger.info("\n--- Querying and Validating All Products ---")
            product_results = session.execute(
                text("SELECT * FROM products;")
            ).mappings().all()

            validated_products = []
            for row in product_results:
                product = Product(
                    id=str(row.get('id') or ''),
                    name=row.get('name'),
                    brand=row.get('brand'),
                    category=row.get('category'),
                    price=float(row.get('price')) if row.get('price') is not None else None,
                    description=row.get('description'),
                    stock=int(row.get('stock')) if row.get('stock') is not None else None,
                    rating=float(row.get('rating')) if row.get('rating') is not None else None
                )
                validated_products.append(product)
            logger.info(f"Successfully validated {len(validated_products)} products.")
            return validated_products
    except SQLAlchemyError as e:
        logger.error(f"Database operation failed in load_all_products: {e}")
        raise