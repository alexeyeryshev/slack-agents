## slack-agents

Minimal FastAPI app to expose Mistral AI agents to Slack via app mentions, replying in thread.

### Prereqs
- Python 3.13
- `uv` package manager (`pipx install uv`)
- Slack app with Bot Token and Signing Secret
- Mistral API key

### Setup
```bash
uv sync
cp .env.example .env
# fill in .env with your keys
```

### Run
```bash
uv run uvicorn src.slack_agents.main:app --host 0.0.0.0 --port 8000
```

Expose the server publicly (e.g., with `ngrok http 8000`) and set Slack Event Subscriptions Request URL to:
```
https://YOUR_TUNNEL/slack/events
```

Subscribe to events: `app_mention`.

### Notes
- Mentions like `@your-bot hello` will trigger a thread reply from the agent.
- Extend `src/slack_agents/agent.py` for custom logic.


