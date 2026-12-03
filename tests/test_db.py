from app.db import load_all_products
from app.db_session import initialize_postgres_engine
from app.models import Product


def test_database_connection_and_product_loading():
    """Verify the database connection and application product-loading path."""
    engine = initialize_postgres_engine()

    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT 1").scalar_one() == 1

    products = load_all_products()

    assert isinstance(products, list)
    assert all(isinstance(product, Product) for product in products)

    print(f"Loaded {len(products)} products")
    for product in products[:3]:
        print(product.model_dump())
