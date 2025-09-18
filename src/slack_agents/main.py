from fastapi import FastAPI
import structlog

from .logging_config import configure_logging

from .slack_app import router as slack_router


configure_logging()
app = FastAPI()
app.include_router(slack_router)
