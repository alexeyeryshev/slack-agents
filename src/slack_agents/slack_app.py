from collections.abc import Awaitable, Mapping
from typing import Callable, cast
import structlog
from structlog.typing import FilteringBoundLogger

from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.fastapi.async_handler import AsyncSlackRequestHandler
from fastapi import APIRouter, Request
from mistralai import models

from .settings import settings
from .agent import agent


app = AsyncApp(signing_secret=settings.slack_signing_secret, token=settings.slack_bot_token)
router = APIRouter()
handler = AsyncSlackRequestHandler(app)
active_threads: set[str] = set()
logger: FilteringBoundLogger = structlog.get_logger("slack_agents.slack")


@app.event("app_mention")
async def handle_app_mention(
    body: Mapping[str, object], say: Callable[..., Awaitable[None]]
) -> None:
    slack_event = cast(Mapping[str, object], body.get("event", {}))
    thread_ts: str | None = cast(str | None, slack_event.get("thread_ts") or slack_event.get("ts"))
    text: str = cast(str, slack_event.get("text", ""))
    channel: str | None = cast(str | None, slack_event.get("channel"))
    logger.info("app_mention received", thread_ts=thread_ts, text_len=len(text), channel=channel)
    parts = text.split(" ", 1)
    user_text: str = parts[1] if len(parts) > 1 else ""

    # For first-time mentions in threads, collect thread history
    dialog: list[models.MessagesTypedDict] | None = None
    if thread_ts and channel and thread_ts not in active_threads:
        logger.info(
            "first mention in thread, collecting history", thread_ts=thread_ts, channel=channel
        )
        dialog = await _collect_thread_messages(thread_ts, channel)
        logger.info("collected thread history", thread_ts=thread_ts, history_length=len(dialog))

    reply_text: str = await agent.reply(user_text, thread_ts, dialog)
    await say(text=reply_text or "", thread_ts=thread_ts)
    if thread_ts:
        active_threads.add(thread_ts)
        logger.info("thread registered", thread_ts=thread_ts, threads_count=len(active_threads))


@app.event("message")
async def handle_thread_message(
    body: Mapping[str, object], say: Callable[..., Awaitable[None]]
) -> None:
    slack_event = cast(Mapping[str, object], body.get("event", {}))
    subtype = cast(str | None, slack_event.get("subtype"))
    if subtype:
        logger.debug("message ignored due to subtype", subtype=subtype)
        return
    thread_ts = cast(str | None, slack_event.get("thread_ts"))
    if not thread_ts or thread_ts not in active_threads:
        logger.debug("message ignored; not in active thread", thread_ts=thread_ts)
        return
    user_id = cast(str | None, slack_event.get("user"))
    if not user_id:
        logger.debug("message ignored; missing user", thread_ts=thread_ts)
        return
    text = cast(str, slack_event.get("text", ""))
    if not text.strip():
        logger.debug("message ignored; empty text", thread_ts=thread_ts)
        return
    logger.info("message in tracked thread", thread_ts=thread_ts, text=text)
    channel = cast(str | None, slack_event.get("channel"))
    if not channel:
        logger.debug("message ignored; missing channel", thread_ts=thread_ts)
        return
    dialog = await _collect_thread_messages(thread_ts, channel)
    logger.info("collected thread messages", thread_ts=thread_ts, dialog=dialog)
    reply_text: str = await agent.reply_with_history(dialog, thread_ts)
    await say(text=reply_text or "", thread_ts=thread_ts)


async def _collect_thread_messages(thread_ts: str, channel: str) -> list[models.MessagesTypedDict]:
    dialog: list[models.MessagesTypedDict] = []
    web_client = app.client
    res = await web_client.conversations_replies(channel=channel, ts=thread_ts)
    messages = res.get("messages", [])  # type: ignore[assignment]
    for m in messages:
        role = "assistant" if m.get("bot_id") else "user"
        text = m.get("text", "")
        if isinstance(text, str) and text:
            if role == "assistant":
                msg: models.AssistantMessageTypedDict = {"role": "assistant", "content": text}
                dialog.append(msg)
            else:
                msg: models.UserMessageTypedDict = {"role": "user", "content": text}
                dialog.append(msg)
    return dialog


@router.post("/slack/events")
async def slack_events(req: Request):
    return await handler.handle(req)


@router.get("/healthz")
async def healthz() -> dict[str, bool]:
    return {"ok": True}
