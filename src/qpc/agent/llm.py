"""Thin wrapper around the Anthropic Claude API.

The language layer is *optional*. When ``ANTHROPIC_API_KEY`` is set and the
``anthropic`` SDK is installed, the copilot uses Claude to parse prompts and
write the strategy narrative. Otherwise it falls back to deterministic
heuristics (see :mod:`qpc.agent.parser` and :mod:`qpc.agent.explain`) so the
project is fully functional offline.

We intentionally keep this wrapper minimal -- one tool-use call for structured
extraction, one text call for prose -- rather than pulling in a heavier agent
framework.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Default model. Override with QPC_MODEL. Sonnet balances quality, latency and
# cost for this lightweight parsing/summarising workload.
DEFAULT_MODEL = "claude-sonnet-4-6"


@dataclass
class LLMConfig:
    api_key: str | None = None
    model: str = DEFAULT_MODEL
    max_tokens: int = 1024

    @classmethod
    def from_env(cls) -> LLMConfig:
        return cls(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            model=os.environ.get("QPC_MODEL", DEFAULT_MODEL),
        )


class LLMClient:
    """Lazily-constructed Claude client. ``available`` is ``False`` if unusable."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()
        self._client = None

    @property
    def available(self) -> bool:
        if not self.config.api_key:
            return False
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.config.api_key)
        return self._client

    def extract(self, system: str, prompt: str, tool: dict) -> dict:
        """Run a single forced tool-use call and return the tool input dict."""
        client = self._ensure_client()
        message = client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": tool["name"]},
            messages=[{"role": "user", "content": prompt}],
        )
        for block in message.content:
            if getattr(block, "type", None) == "tool_use":
                return dict(block.input)
        raise RuntimeError("Claude did not return a tool_use block.")

    def write(self, system: str, prompt: str) -> str:
        """Run a single text completion and return the joined text."""
        client = self._ensure_client()
        message = client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        ).strip()
