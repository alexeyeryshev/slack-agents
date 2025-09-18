from fastapi import FastAPI

from .slack_app import router as slack_router


app = FastAPI()
app.include_router(slack_router)
