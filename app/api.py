import logging
import time
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agents import run_query

logger = logging.getLogger(__name__)
router = APIRouter()


class QueryInput(BaseModel):
    query: str


@router.post("/query")
async def handle_query(input: QueryInput):
    """Send a user question through the SmartShop multi-agent workflow."""
    session_id = f"api-session-{uuid.uuid4()}"
    start_time = time.perf_counter()

    logger.info(
        "POST /query started session_id=%s query_length=%d",
        session_id,
        len(input.query),
    )

    try:
        response = run_query(input.query, session_id)
        duration = time.perf_counter() - start_time
        logger.info(
            "POST /query completed session_id=%s duration=%.2fs output_chars=%d",
            session_id,
            duration,
            len(response),
        )
        return {"response": response}
    except Exception as exc:
        duration = time.perf_counter() - start_time
        logger.exception(
            "POST /query failed session_id=%s duration=%.2fs",
            session_id,
            duration,
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/")
async def homepage():
    return {"message": "Welcome to SmartShop AI!"}