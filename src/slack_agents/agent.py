from collections.abc import Sequence

from mistralai import Mistral, models
from .settings import settings


class MistralAgent:
    def __init__(self) -> None:
        self.client: Mistral = Mistral(api_key=settings.mistral_api_key)
        self.model: str = settings.mistral_model
        self.system_prompt: str = settings.agent_system_prompt

    async def reply(self, user_text: str) -> str:
        messages: list[models.MessagesTypedDict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_text},
        ]
        response: models.ChatCompletionResponse = await self.client.chat.complete_async(
            model=self.model,
            messages=messages,
        )
        if response.choices:
            content = response.choices[0].message.content
            if isinstance(content, str):
                return content
            if isinstance(content, Sequence) and content:
                parts: list[str] = []
                for chunk in content:
                    text = getattr(chunk, "text", None)
                    if isinstance(text, str):
                        parts.append(text)
                return "".join(parts)
        return ""


agent = MistralAgent()
