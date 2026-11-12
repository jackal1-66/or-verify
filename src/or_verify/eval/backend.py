"""Model backends. One implementation covers both local and hosted models.

vLLM serves a local open-weight model behind the same OpenAI-compatible HTTP API that
hosted providers expose, so "local model or API" is a matter of ``base_url`` and
``model``. ``scripts/serve_vllm.sh`` starts the local server. An API key, when needed,
is read from an environment variable and never written anywhere.
"""

import os
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str | None  # "stop", or "length" if cut off at max_tokens


@dataclass(frozen=True)
class SamplingConfig:
    n: int = 8
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 4096
    seed: int = 0


class Backend(Protocol):
    def complete(
        self, messages: list[dict[str, str]], config: SamplingConfig, seed: int
    ) -> list[Completion]: ...


class OpenAICompatible:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 600.0,
        max_retries: int = 5,
    ) -> None:
        self.model = model
        self.client = OpenAI(
            base_url=base_url,
            # A local vLLM server accepts any key; hosted APIs read it from the environment.
            api_key=os.environ.get(api_key_env, "unused-for-local-servers"),
            timeout=timeout,
            max_retries=max_retries,  # exponential back-off on connection errors and 429/5xx
        )

    def complete(
        self, messages: list[dict[str, str]], config: SamplingConfig, seed: int
    ) -> list[Completion]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            n=config.n,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            seed=seed,
        )
        choices = sorted(response.choices, key=lambda c: c.index)
        return [Completion(c.message.content or "", c.finish_reason) for c in choices]
