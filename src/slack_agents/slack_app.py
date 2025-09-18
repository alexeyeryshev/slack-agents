from collections.abc import Awaitable, Mapping
from typing import Callable, cast

from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.fastapi.async_handler import AsyncSlackRequestHandler
from fastapi import APIRouter, Request

from .settings import settings
from .agent import agent


app = AsyncApp(signing_secret=settings.slack_signing_secret, token=settings.slack_bot_token)
router = APIRouter()
handler = AsyncSlackRequestHandler(app)


@app.event("app_mention")
async def handle_app_mention(
    body: Mapping[str, object], say: Callable[..., Awaitable[None]]
) -> None:
    slack_event = cast(Mapping[str, object], body.get("event", {}))
    thread_ts: str | None = cast(str | None, slack_event.get("thread_ts") or slack_event.get("ts"))
    text: str = cast(str, slack_event.get("text", ""))
    parts = text.split(" ", 1)
    user_text: str = parts[1] if len(parts) > 1 else ""
    reply_text: str = await agent.reply(user_text)
    await say(text=reply_text or "", thread_ts=thread_ts)


@router.post("/slack/events")
async def slack_events(req: Request):
    return await handler.handle(req)


@router.get("/healthz")
async def healthz() -> dict[str, bool]:
    return {"ok": True}
