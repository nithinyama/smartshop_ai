import uuid

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.agents import run_query

router = APIRouter()


class QueryInput(BaseModel):
    query: str


@router.post("/query")
async def handle_query(input: QueryInput):
    """Send a user question through the SmartShop multi-agent workflow."""
    try:
        session_id = f"api-session-{uuid.uuid4()}"
        response = run_query(input.query, session_id)
        return {"response": response}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/config")
async def config(request: Request):
    """Return public frontend configuration."""
    api_base_url = getattr(request.app.state, "api_base_url", None)
    return {"api_base_url": api_base_url}


@router.get("/")
async def homepage():
    return {"message": "Welcome to SmartShop AI!"}