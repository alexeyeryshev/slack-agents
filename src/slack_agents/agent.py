import structlog

from mistralai import Mistral, models
from .settings import settings


class MistralAgent:
    def __init__(self) -> None:
        self.client: Mistral = Mistral(api_key=settings.mistral_api_key)
        self.agent_id: str = "ag:8e2706f0:20250918:slack-agent:00879c2a"
        self.system_prompt: str = settings.agent_system_prompt
        self.logger: structlog.BoundLogger = structlog.get_logger("slack_agents.agent")
        self.conversation_id: str | None = None

    async def reply(self, user_text: str) -> str:
        self.logger.info(
            "agent.reply", text_len=len(user_text), has_conversation=bool(self.conversation_id)
        )

        try:
            if not self.conversation_id:
                # Start new conversation
                self.logger.info("starting new conversation", agent_id=self.agent_id)
                response = self.client.beta.conversations.start(
                    agent_id=self.agent_id,
                    inputs=user_text,
                )
                self.conversation_id = response.conversation_id
                self.logger.info("conversation started", conversation_id=self.conversation_id)
            else:
                # Continue existing conversation
                self.logger.info("continuing conversation", conversation_id=self.conversation_id)
                response = self.client.beta.conversations.append(
                    conversation_id=self.conversation_id,
                    inputs=user_text,
                )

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

    async def reply_with_history(self, dialog: list[models.MessagesTypedDict]) -> str:
        self.logger.info(
            "agent.reply_with_history",
            dialog_length=len(dialog),
            has_conversation=bool(self.conversation_id),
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
            if not self.conversation_id:
                # Start new conversation with history
                self.logger.info(
                    "starting conversation with history",
                    agent_id=self.agent_id,
                    history_length=len(conversation),
                )
                response = self.client.beta.conversations.start(
                    agent_id=self.agent_id,
                    inputs=conversation,
                )
                self.conversation_id = response.conversation_id
                self.logger.info(
                    "conversation with history started", conversation_id=self.conversation_id
                )
            else:
                # Continue existing conversation
                self.logger.info(
                    "continuing conversation with history",
                    conversation_id=self.conversation_id,
                    history_length=len(conversation),
                )
                response = self.client.beta.conversations.append(
                    conversation_id=self.conversation_id,
                    inputs=conversation[-1]["content"] if conversation else "",
                )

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
