import logging
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import router


LOG_FILE = Path.cwd() / "smart_shop_ai.log"
formatter = logging.Formatter(
    "%(asctime)s %(levelname)s %(name)s: %(message)s"
)
file_handler = logging.FileHandler(LOG_FILE)
file_handler.setFormatter(formatter)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
if not any(
    getattr(handler, "smart_shop_ai_handler", False)
    for handler in root_logger.handlers
):
    file_handler.smart_shop_ai_handler = True
    console_handler.smart_shop_ai_handler = True
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

app = FastAPI(title="SmartShop AI")

print("SmartShop AI application started", flush=True)

allowed_origins = {
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS",
                            "http://localhost:7860,http://127.0.0.1:7860,https://smartshopai-static.vercel.app")
                            .split(",")
    if origin.strip()
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(allowed_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(router)
app.mount("/static", StaticFiles(directory="static", html=True), name="static")


@app.middleware("http")
async def log_cors_origin(request: Request, call_next):
    """Log request origin metadata before delegating to the application."""

    origin = request.headers.get("origin")
    origin_hostname = urlsplit(origin).hostname if origin else "none"

    logger = logging.getLogger("smart_shop_ai.cors")
    logger.info(
        "CORS request origin_hostname=%s method=%s path=%s",
        origin_hostname,
        request.method,
        request.url.path,
    )

    return await call_next(request)
