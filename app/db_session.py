"""PostgreSQL SQLAlchemy engine and session helpers."""

from contextlib import contextmanager
import logging
import os
from typing import Iterator

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
import urllib.request

load_dotenv()

logger = logging.getLogger(__name__)
engine = None
SessionLocal = None


def initialize_postgres_engine():
    """
    Initializes an optimized SQLAlchemy engine with connection pooling parameters, 
    custom timeout configurations, and robust SSL connection verification.
    Returns the SQLAlchemy engine instance."""
    global engine, SessionLocal

    if engine is not None:
        return engine

    database_url = os.getenv("DATABASE_URL")
    if database_url:
        connection_uri = database_url
        connect_args = {}
    else:
        password = os.getenv("DB_PWD")
        host = os.getenv("DB_HOST")
        database = os.getenv("DB_NAME")
        user = os.getenv("DB_USER")
        port = os.getenv("DB_PORT")

        if not password or not host:
            raise RuntimeError("Configure DATABASE_URL or DB_PWD and DB_HOST")

        connection_uri = (
            f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
        )
        ssl_cert_path = os.getenv("DB_SSLROOTCERT", "")
        if not ssl_cert_path:
            logger.info("Downloading SSL Certificate...")
            url = os.getenv("DB_SSLROOTCERTURL")
            urllib.request.urlretrieve(url, ssl_cert_path)

        connect_args = {"sslmode": os.getenv("DB_SSLMODE", "require")}
        connect_args["sslrootcert"] = ssl_cert_path
        connect_args["connect_timeout"] = int(os.getenv("DB_CONNECT_TIMEOUT"))

    try:
        engine = create_engine(
            connection_uri,
            pool_size=int(os.getenv("DB_POOL_SIZE")),
            max_overflow=int(os.getenv("DB_MAX_OVERFLOW")),
            pool_recycle=int(os.getenv("DB_POOL_RECYCLE")),
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            bind=engine,
        )
        logger.info("PostgreSQL SQLAlchemy engine initialized.")
        return engine
    except SQLAlchemyError as exc:
        logger.error("Failed to initialize the database engine: %s", exc)
        raise


@contextmanager
def get_db_session() -> Iterator[Session]:
    """Context manager that yields a database session, automatically committing
    successful transactions and performing clean rollbacks on errors.
    """
    global SessionLocal

    if SessionLocal is None:
        initialize_postgres_engine()

    session = SessionLocal()
    try:
        session.begin()
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()