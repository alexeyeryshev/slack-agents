from mistralai import Mistral
from .settings import settings


class MistralAgent:
    def __init__(self) -> None:
        self.client = Mistral(api_key=settings.mistral_api_key)
        self.model = settings.mistral_model
        self.system_prompt = settings.agent_system_prompt

    async def reply(self, user_text: str) -> str:
        response = await self.client.chat.complete_async(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_text},
            ],
        )
        choice = response.choices[0].message
        return choice.get("content") or ""


agent = MistralAgent()
