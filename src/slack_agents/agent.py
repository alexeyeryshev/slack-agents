import structlog

from mistralai import Mistral, models
from .settings import settings

agent_handle_to_id = {
    "default": "ag:8e2706f0:20250918:slack-agent:00879c2a",
    "tldr": "ag:8e2706f0:20250918:tldr:748a780f",
    "doc": "ag:8e2706f0:20250918:doc:cb2937fb",
}


class MistralAgent:
    def __init__(self) -> None:
        self.client: Mistral = Mistral(api_key=settings.mistral_api_key)
        self.system_prompt: str = settings.agent_system_prompt
        self.logger: structlog.BoundLogger = structlog.get_logger("slack_agents.agent")
        # Track conversations per thread: {thread_ts: {"conversation_id": str, "agent_id": str}}
        self.thread_conversations: dict[str, dict[str, str]] = {}

    def parse_agent_mention(self, text: str) -> tuple[str, str]:
        """Parse text for +agent_id mentions and return (cleaned_text, agent_id)"""
        import re

        # Look for +agent_id pattern
        pattern = r"\+(\w+)"
        match = re.search(pattern, text)

        if match:
            agent_handle = match.group(1).lower()
            if agent_handle in agent_handle_to_id:
                # Remove the +agent_id from text
                cleaned_text = re.sub(pattern, "", text).strip()
                agent_id = agent_handle_to_id[agent_handle]
                self.logger.info("agent selected", handle=agent_handle, agent_id=agent_id)
                return cleaned_text, agent_id
            else:
                self.logger.warning(
                    "unknown agent handle",
                    handle=agent_handle,
                    available=list(agent_handle_to_id.keys()),
                )

        # Default agent
        return text, agent_handle_to_id["default"]

    async def reply(
        self,
        user_text: str,
        thread_ts: str | None = None,
        dialog: list[models.MessagesTypedDict] | None = None,
    ) -> str:
        # Parse for agent selection
        cleaned_text, selected_agent_id = self.parse_agent_mention(user_text)

        # Get or create thread conversation
        if not thread_ts:
            thread_ts = "direct"  # For non-threaded messages

        thread_data = self.thread_conversations.get(thread_ts, {})
        current_agent_id = thread_data.get("agent_id", agent_handle_to_id["default"])
        conversation_id = thread_data.get("conversation_id")

        # Check if agent changed for this thread
        if selected_agent_id != current_agent_id:
            self.logger.info(
                "switching agent in thread",
                thread_ts=thread_ts,
                old_agent=current_agent_id,
                new_agent=selected_agent_id,
            )
            # Reset conversation when switching agents
            conversation_id = None

        self.logger.info(
            "agent.reply",
            text_len=len(cleaned_text),
            has_conversation=bool(conversation_id),
            agent_id=selected_agent_id,
            thread_ts=thread_ts,
            has_dialog=bool(dialog),
        )

        try:
            if not conversation_id:
                # For first-time mentions in threads, use provided dialog if available
                if thread_ts != "direct" and dialog:
                    self.logger.info(
                        "using provided thread history to start conversation",
                        history_length=len(dialog),
                    )
                    # Convert dialog to conversation format for agent API
                    conversation: list[dict[str, str]] = []
                    for msg in dialog:
                        if msg["role"] == "user":
                            conversation.append({"role": "user", "content": str(msg["content"])})
                        elif msg["role"] == "assistant":
                            conversation.append(
                                {"role": "assistant", "content": str(msg["content"])}
                            )

                    response = self.client.beta.conversations.start(
                        agent_id=selected_agent_id,
                        inputs=conversation,
                    )
                else:
                    # Direct message or no dialog, use mention text
                    self.logger.info(
                        "starting new conversation with mention text",
                        agent_id=selected_agent_id,
                        thread_ts=thread_ts,
                    )
                    response = self.client.beta.conversations.start(
                        agent_id=selected_agent_id,
                        inputs=cleaned_text,
                    )
                conversation_id = response.conversation_id
                self.logger.info(
                    "conversation started", conversation_id=conversation_id, thread_ts=thread_ts
                )
            else:
                # Continue existing conversation
                self.logger.info(
                    "continuing conversation", conversation_id=conversation_id, thread_ts=thread_ts
                )
                response = self.client.beta.conversations.append(
                    conversation_id=conversation_id,
                    inputs=cleaned_text,
                )

            # Update thread conversation data
            self.thread_conversations[thread_ts] = {
                "conversation_id": conversation_id,
                "agent_id": selected_agent_id,
            }

            self.logger.debug(
                "response received",
                has_outputs=hasattr(response, "outputs"),
                outputs_count=len(response.outputs)
                if hasattr(response, "outputs") and response.outputs
                else 0,
            )

            if hasattr(response, "outputs") and response.outputs:
                # Get the first output from the agent
                output = response.outputs[0]
                self.logger.debug(
                    "processing output",
                    has_content=hasattr(output, "content"),
                    content_type=type(output.content).__name__
                    if hasattr(output, "content")
                    else "None",
                )

                if hasattr(output, "content") and output.content:
                    content = output.content
                    if isinstance(content, str):
                        self.logger.info("agent.reply.success", chars=len(content))
                        return content
                    else:
                        self.logger.warning(
                            "agent.reply.unexpected_content_type",
                            content_type=type(content).__name__,
                        )
            else:
                self.logger.warning("agent.reply.no_outputs", response_type=type(response).__name__)

        except Exception as e:
            self.logger.error("agent.reply.error", error=str(e), error_type=type(e).__name__)

        return ""

    async def reply_with_history(
        self, dialog: list[models.MessagesTypedDict], thread_ts: str | None = None
    ) -> str:
        # Check the last user message for agent selection
        last_user_msg = None
        for msg in reversed(dialog):
            if msg["role"] == "user":
                last_user_msg = str(msg["content"])
                break

        # Parse for agent selection
        if last_user_msg:
            cleaned_text, selected_agent_id = self.parse_agent_mention(last_user_msg)
            # Update the last message with cleaned text
            if dialog:
                dialog[-1]["content"] = cleaned_text
        else:
            selected_agent_id = agent_handle_to_id["default"]

        # Get or create thread conversation
        if not thread_ts:
            thread_ts = "direct"  # For non-threaded messages

        thread_data = self.thread_conversations.get(thread_ts, {})
        current_agent_id = thread_data.get("agent_id", agent_handle_to_id["default"])
        conversation_id = thread_data.get("conversation_id")

        # Check if agent changed for this thread
        if selected_agent_id != current_agent_id:
            self.logger.info(
                "switching agent in thread history",
                thread_ts=thread_ts,
                old_agent=current_agent_id,
                new_agent=selected_agent_id,
            )
            # Reset conversation when switching agents
            conversation_id = None

        self.logger.info(
            "agent.reply_with_history",
            dialog_length=len(dialog),
            has_conversation=bool(conversation_id),
            agent_id=selected_agent_id,
            thread_ts=thread_ts,
        )

        # Convert dialog to conversation format for agent API
        conversation: list[dict[str, str]] = []
        for msg in dialog:
            if msg["role"] == "user":
                conversation.append({"role": "user", "content": str(msg["content"])})
            elif msg["role"] == "assistant":
                conversation.append({"role": "assistant", "content": str(msg["content"])})

        self.logger.debug("conversation converted", conversation_length=len(conversation))

        try:
            if not conversation_id:
                # Start new conversation with history
                self.logger.info(
                    "starting conversation with history",
                    agent_id=selected_agent_id,
                    history_length=len(conversation),
                    thread_ts=thread_ts,
                )
                response = self.client.beta.conversations.start(
                    agent_id=selected_agent_id,
                    inputs=conversation,
                )
                conversation_id = response.conversation_id
                self.logger.info(
                    "conversation with history started",
                    conversation_id=conversation_id,
                    thread_ts=thread_ts,
                )
            else:
                # Continue existing conversation
                self.logger.info(
                    "continuing conversation with history",
                    conversation_id=conversation_id,
                    history_length=len(conversation),
                    thread_ts=thread_ts,
                )
                response = self.client.beta.conversations.append(
                    conversation_id=conversation_id,
                    inputs=conversation[-1]["content"] if conversation else "",
                )

            # Update thread conversation data
            self.thread_conversations[thread_ts] = {
                "conversation_id": conversation_id,
                "agent_id": selected_agent_id,
            }

            self.logger.debug(
                "response received",
                has_outputs=hasattr(response, "outputs"),
                outputs_count=len(response.outputs)
                if hasattr(response, "outputs") and response.outputs
                else 0,
            )

            if hasattr(response, "outputs") and response.outputs:
                # Get the first output from the agent
                output = response.outputs[0]
                self.logger.debug(
                    "processing output",
                    has_content=hasattr(output, "content"),
                    content_type=type(output.content).__name__
                    if hasattr(output, "content")
                    else "None",
                )

                if hasattr(output, "content") and output.content:
                    content = output.content
                    if isinstance(content, str):
                        self.logger.info("agent.reply_with_history.success", chars=len(content))
                        return content
                    else:
                        self.logger.warning(
                            "agent.reply_with_history.unexpected_content_type",
                            content_type=type(content).__name__,
                        )
            else:
                self.logger.warning(
                    "agent.reply_with_history.no_outputs", response_type=type(response).__name__
                )

        except Exception as e:
            self.logger.error(
                "agent.reply_with_history.error", error=str(e), error_type=type(e).__name__
            )

        return ""


agent = MistralAgent()
