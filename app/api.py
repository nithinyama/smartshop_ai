import logging
import time
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.agents import run_query

logger = logging.getLogger(__name__)
router = APIRouter()


class QueryInput(BaseModel):
    """Validated request payload for SmartShop queries."""

    query: str = Field(..., min_length=1, max_length=500)
    session_id: str | None = None


@router.post("/query")
async def handle_query(input: QueryInput):
    """Validate an input, run the multi-agent workflow, and return its report."""
    input.query = input.query.strip()
    if not input.query:
        raise HTTPException(status_code=422, detail="Query cannot be blank.")

    session_id = input.session_id.strip() if input.session_id else ""
    if not session_id:
        session_id = f"api-session-{uuid.uuid4()}"

    start_time = time.perf_counter()
    logger.info("="*60)
    logger.info(
        "Request received session_id=%s query_length=%d",
        session_id,
        len(input.query),
    )
    logger.info("="*60)

    try:
        response = run_query(input.query, session_id)
        duration = time.perf_counter() - start_time
        logger.info("="*60)
        logger.info(
            "Request completed session_id=%s duration=%.2fs output_chars=%d",
            session_id,
            duration,
            len(response),
        )
        logger.info("="*60)
        return {"response": response, "session_id": session_id}
    except Exception as exc:
        duration = time.perf_counter() - start_time
        logger.info("="*60)
        logger.exception(
            "Request failed session_id=%s duration=%.2fs",
            session_id,
            duration,
        )
        logger.info("="*60)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/")
async def homepage():
    """Return a basic service welcome response."""
    return {"message": "Welcome to SmartShop AI!"}