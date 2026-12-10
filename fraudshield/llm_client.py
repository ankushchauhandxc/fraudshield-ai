"""Model clients for the AI investigator.

Two providers are supported, chosen with FRAUDSHIELD_LLM_PROVIDER:
  * ``anthropic`` (default): the Claude API. Credentials come from the
    environment (ANTHROPIC_API_KEY, or a profile from ``ant auth login``).
  * ``bedrock``: Claude on Amazon Bedrock. Credentials come from the standard
    AWS chain; the region from AWS_REGION.
  * ``none``: never call a model (rule-based review only).

No key or secret is read from or written to the repository. Any failure to
reach the model raises ModelUnavailable, which the investigator turns into the
rule-based fallback.
"""
from __future__ import annotations

import os
from typing import Protocol

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
MAX_TOKENS = 16000


class ModelUnavailable(RuntimeError):
    """The model could not produce an answer (no credentials, network, refusal, etc.)."""


class ModelClient(Protocol):
    name: str

    def generate(self, system: str, user: str, schema: dict) -> str:
        """Return the model's JSON text for the given prompt and output schema."""
        ...


def _first_text(response) -> str:
    if response.stop_reason == "refusal":
        raise ModelUnavailable("The model declined the request (stop_reason=refusal).")
    if response.stop_reason == "max_tokens":
        raise ModelUnavailable("The model's answer was cut off at the token limit.")
    for block in response.content:
        if block.type == "text":
            return block.text
    raise ModelUnavailable("The model returned no text output.")


def _call(fn, *args, **kwargs):
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ModelUnavailable("The 'anthropic' package is not installed.") from exc
    try:
        return fn(*args, **kwargs)
    except anthropic.AuthenticationError as exc:
        raise ModelUnavailable("Model credentials were rejected.") from exc
    except anthropic.PermissionDeniedError as exc:
        raise ModelUnavailable("Model credentials lack permission for this model.") from exc
    except anthropic.NotFoundError as exc:
        raise ModelUnavailable("Model or endpoint not found; check FRAUDSHIELD_MODEL.") from exc
    except anthropic.RateLimitError as exc:
        raise ModelUnavailable("Model rate limit reached after retries.") from exc
    except anthropic.APIStatusError as exc:
        raise ModelUnavailable(f"Model API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise ModelUnavailable("Could not connect to the model endpoint.") from exc
    except TypeError as exc:
        # The SDK raises TypeError at request time when no credentials resolve.
        if "authentication" in str(exc).lower():
            raise ModelUnavailable(
                "No model credentials found. Set ANTHROPIC_API_KEY (or run `ant auth login`), "
                "or use FRAUDSHIELD_LLM_PROVIDER=bedrock with AWS credentials.") from exc
        raise
    except anthropic.AnthropicError as exc:
        # Raised by the client constructor when no credentials are configured.
        raise ModelUnavailable(f"Model client not configured: {exc}") from exc


class AnthropicClient:
    """Claude API, with structured JSON output and server-side refusal fallbacks."""

    def __init__(self, model: str | None = None, effort: str | None = None,
                 server_fallbacks: bool | None = None):
        import anthropic

        self.model = model or os.environ.get("FRAUDSHIELD_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("FRAUDSHIELD_EFFORT", DEFAULT_EFFORT)
        if server_fallbacks is None:
            server_fallbacks = os.environ.get("FRAUDSHIELD_SERVER_FALLBACKS", "1") != "0"
        self.server_fallbacks = server_fallbacks
        self.name = f"anthropic:{self.model}"
        self._client = _call(anthropic.Anthropic)

    def generate(self, system: str, user: str, schema: dict) -> str:
        kwargs = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        if self.server_fallbacks:
            # If the model declines, the API re-runs the request on a fallback model.
            response = _call(self._client.beta.messages.create,
                             betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            response = _call(self._client.messages.create, **kwargs)
        return _first_text(response)


class BedrockClient:
    """Claude on Amazon Bedrock (Mantle endpoint), with structured JSON output."""

    def __init__(self, model: str | None = None, effort: str | None = None, region: str | None = None):
        import anthropic

        self.model = model or os.environ.get("FRAUDSHIELD_MODEL", f"anthropic.{DEFAULT_MODEL}")
        self.effort = effort or os.environ.get("FRAUDSHIELD_EFFORT", DEFAULT_EFFORT)
        region = region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        if not region:
            raise ModelUnavailable("Set AWS_REGION to use Bedrock.")
        self.name = f"bedrock:{self.model}"
        self._client = _call(anthropic.AnthropicBedrockMantle, aws_region=region)

    def generate(self, system: str, user: str, schema: dict) -> str:
        response = _call(
            self._client.messages.create,
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        return _first_text(response)


def client_from_env() -> ModelClient:
    """Build the configured client, or raise ModelUnavailable with the reason."""
    provider = os.environ.get("FRAUDSHIELD_LLM_PROVIDER", "anthropic").strip().lower()
    if provider in ("none", "off", "offline"):
        raise ModelUnavailable("Model calls are turned off (FRAUDSHIELD_LLM_PROVIDER=none).")
    try:
        if provider == "anthropic":
            return AnthropicClient()
        if provider == "bedrock":
            return BedrockClient()
    except ImportError as exc:
        raise ModelUnavailable("The 'anthropic' package is not installed.") from exc
    raise ModelUnavailable(f"Unknown FRAUDSHIELD_LLM_PROVIDER '{provider}'.")
