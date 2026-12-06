from __future__ import annotations

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from app.core.config import Settings
from app.core.errors import CompanyAIError


class ChatLLM:
    """Groq chat through its OpenAI-compatible endpoint."""

    def __init__(self, settings: Settings, client: OpenAI | None = None):
        self.settings = settings
        self.client = client or OpenAI(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
            max_retries=0,
            timeout=settings.answer_timeout_s,
        )

    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int | None = None,
    ) -> str:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        response = self.client.chat.completions.create(
            model=self.settings.groq_model,
            messages=messages,
            temperature=0,
            max_completion_tokens=max_tokens or self.settings.max_completion_tokens,
            reasoning_effort=self.settings.groq_reasoning_effort,
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise CompanyAIError(
                "upstream_empty",
                "The language model returned no answer (reasoning budget exhausted)",
                502,
            )
        return content.strip()
