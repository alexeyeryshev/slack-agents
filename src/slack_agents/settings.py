from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    slack_signing_secret: str
    slack_bot_token: str

    mistral_api_key: str
    mistral_model: str = "ministral-8b-latest"

    agent_system_prompt: str = "You are a helpful assistant for Slack."


settings = Settings()  # type: ignore[call-arg]
