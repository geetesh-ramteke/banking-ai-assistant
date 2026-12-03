from __future__ import annotations

from app.config import Settings


class LLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = None
        if settings.anthropic_api_key:
            import anthropic
            self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key,
                                              timeout=settings.llm_timeout_s, max_retries=1)

    @property
    def available(self) -> bool:
        return self.client is not None

    def complete(self, system: str, user: str, max_tokens: int = 400) -> str:
        resp = self.client.messages.create(
            model=self.settings.llm_model, max_tokens=max_tokens, temperature=0,
            system=system, messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
