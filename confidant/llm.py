"""Nebius Token Factory client (OpenAI-compatible) and Nemotron model selection.

``TokenFactory.chat`` returns only the final answer: Nemotron reasoning traces,
whether in ``reasoning_content`` or inline ``<think>`` blocks, never reach the
user, while their tokens still count in the reported usage. Receipts for these
calls are written by the assistant, which knows which memories each one carried.

Two behaviours of Token Factory measured on 28 October 2026 (scripts/probe_reasoning.py):
a reply that reaches ``max_tokens`` before its reasoning trace closes may arrive with
the unfinished trace as its answer text, untagged, so a caller must not use the text
of a ``truncated`` result; and ``thinking=False`` switches reasoning off through the
chat template (``chat_template_kwargs.enable_thinking``), which Nemotron 3 honours.

Token Factory retires Nemotron 3 Ultra, Super and Nano 30B-A3B from Serverless on
21 December 2026 (DEPRECATED_MODELS). Model selection now prefers the replacements
Nebius recommends, Nemotron 3.5 Super VL and Nemotron 3.5 Lightning; the two
behaviours above have not been measured on them yet.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import env
from .net import ServiceError, request_json

DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
SERVICE = "Nebius Token Factory"
KEY_ENV = "NEBIUS_API_KEY"

# Serverless models that Token Factory retires on 21 December 2026, each with the replacement Nebius
# recommends. Requests sent to a retired id are not rerouted, and /v1/models may still list one, so
# they are never picked from the catalog and an override naming one is refused.
DEPRECATIONS_URL = "https://docs.tokenfactory.nebius.com/model-deprecations-december-2026"
DEPRECATED_MODELS = {
    "google/gemma-3-27b-it": "zai-org/GLM-5.3-Flash",
    "MiniMaxAI/MiniMax-M3": "nvidia/Nemotron-3.5-Super-VL",
    "NousResearch/Hermes-4-405B": "zai-org/GLM-5.3-Flash",
    "nvidia/nemotron-3-super-120b-a12b": "nvidia/Nemotron-3.5-Super-VL",
    "nvidia/Nemotron-3-Ultra-550b-a55b": "nvidia/Nemotron-3.5-Super-VL",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B": "nvidia/Nemotron-3_5-Lightning",
    "zai-org/GLM-5.2": "zai-org/GLM-5.4",
}

# Model choice per role: the first preference with a usable match wins (matched
# case-insensitively on the part of the id after the last "/"). Nebius's replacement
# for Nemotron 3 Ultra and Super answers, its replacement for Nemotron 3 Nano routes,
# and each role falls back on the other's model. Token Factory writes the version
# both ways (Nemotron-3.5-Super-VL, Nemotron-3_5-Lightning), so both spellings are listed.
REASON_PREFERENCE = (
    "nemotron-3.5-super-vl", "nemotron-3_5-super-vl", "nemotron-3.5-super", "nemotron-3_5-super",
    "nemotron-3_5-lightning", "nemotron-3.5-lightning",
)
FAST_PREFERENCE = (
    "nemotron-3_5-lightning", "nemotron-3.5-lightning",
    "nemotron-3.5-super-vl", "nemotron-3_5-super-vl", "nemotron-3.5-super", "nemotron-3_5-super",
)
# Never picked: variants (omni, kvoff) and models that do not chat (embedding, reranking, reward, guard).
SKIPPED_MARKERS = ("omni", "kvoff", "embed", "rerank", "reward", "guard")
SERVERLESS_SUFFIX = "-serverless"
ROLE_ENV = {"reason": "CONFIDANT_MODEL_REASON", "fast": "CONFIDANT_MODEL_FAST"}

# Approximate Token Factory list prices in USD per million input / output tokens
# (October 2026), matched on the model name. Receipts show them as estimates only.
# Nemotron 3.5 Super VL is priced by the "super" row: its own price was not checked.
PRICES_PER_MILLION = (
    ("llama-3_1-nemotron-ultra", 0.60, 1.80),
    ("ultra", 1.00, 3.00),
    ("super", 0.30, 0.90),
    ("lightning", 0.06, 0.24),
    ("nano", 0.06, 0.24),
)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ModelSelectionError(ValueError):
    """No model in the catalog fits a role; the message lists what is available."""


class ModelCatalog(Protocol):
    """Anything that can list model ids (TokenFactory, or a test double)."""

    def list_models(self) -> list[str]:
        """Model ids available to the caller."""
        ...


@dataclass(frozen=True)
class ChatResult:
    """One chat completion: final answer text (no reasoning trace) and usage."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    model: str
    finish_reason: str = ""
    unanswered: tuple[str, ...] = ()  # earlier attempts of this call that left and got no answer (retried)

    @property
    def truncated(self) -> bool:
        """The model stopped at ``max_tokens``: the text is unfinished, or an unfinished reasoning trace."""
        return self.finish_reason == "length"


def _count(value: object) -> int:
    """A token count from a reply's usage field, or 0 when it is missing or not a number ("12k", "n/a")."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float) and value.is_integer():
        return max(int(value), 0)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return 0


def strip_reasoning(text: str) -> str:
    """The final answer without its reasoning trace.

    Removes ``<think>…</think>`` blocks; when a closing ``</think>`` is left over
    (an unterminated or untagged leading trace), keeps only what follows the last
    one; a trace that never closes leaves no answer at all.
    """
    cleaned = _THINK_BLOCK.sub("", text)
    lowered = cleaned.lower()
    if "</think>" in lowered:
        cleaned = cleaned[lowered.rindex("</think>") + len("</think>"):]
    elif lowered.lstrip().startswith("<think>"):
        return ""
    return cleaned.strip()


def _name(model_id: str) -> str:
    """Lower-cased model name: the part of the id after the last "/"."""
    return model_id.rsplit("/", 1)[-1].lower()


def _base_name(model_id: str) -> str:
    """Lower-cased model name without a trailing ``-serverless`` suffix."""
    return _name(model_id).removesuffix(SERVERLESS_SUFFIX)


# Retired model names, with and without the "NVIDIA-" prefix (the October 2026 catalog listed
# Nemotron 3 Nano 30B-A3B both ways), mapped to the replacement Nebius recommends.
_RETIRED_NAMES = {
    name: replacement
    for model_id, replacement in DEPRECATED_MODELS.items()
    for name in (_base_name(model_id), _base_name(model_id).removeprefix("nvidia-"))
}


def _retired_replacement(model_id: str) -> str | None:
    """The recommended replacement when ``model_id`` is retired on 21 December 2026, else None."""
    return _RETIRED_NAMES.get(_base_name(model_id))


def _first_match(ids: Sequence[str], preferences: Sequence[str]) -> str | None:
    """The best id for the first preference that matches any of ``ids``.

    The single tie-break: when both "X" and "X-serverless" match, "X" wins;
    otherwise the first match in sorted order.
    """
    for keyword in preferences:
        matches = [model_id for model_id in ids if keyword in _name(model_id)]
        if matches:
            names = {_name(model_id) for model_id in matches}
            preferred = [
                model_id for model_id in matches
                if not (
                    _name(model_id).endswith(SERVERLESS_SUFFIX)
                    and _name(model_id)[: -len(SERVERLESS_SUFFIX)] in names
                )
            ]
            return preferred[0]
    return None


def pick_models(ids: Iterable[str]) -> dict[str, str]:
    """Choose ``{"reason": id, "fast": id}`` from a model catalog.

    reason: first available of REASON_PREFERENCE; fast: first available of
    FAST_PREFERENCE. Ids retired on 21 December 2026 (DEPRECATED_MODELS, whatever their
    letter case, with or without "-serverless") and ids carrying SKIPPED_MARKERS are never picked.
    The environment variables CONFIDANT_MODEL_REASON and CONFIDANT_MODEL_FAST win over
    the catalog, unless they name a retired model. Raises ModelSelectionError listing
    the available ids when a role has no match, or naming the variable and the
    recommended replacement when an override is retired.
    """
    catalog = sorted(set(ids))
    retired = [model_id for model_id in catalog if _retired_replacement(model_id)]
    usable = [
        model_id for model_id in catalog
        if model_id not in retired and not any(m in _name(model_id) for m in SKIPPED_MARKERS)
    ]
    chosen: dict[str, str] = {}
    for role, preferences in (("reason", REASON_PREFERENCE), ("fast", FAST_PREFERENCE)):
        override = env(ROLE_ENV[role])
        replacement = _retired_replacement(override) if override else None
        if replacement:
            raise ModelSelectionError(
                f"{ROLE_ENV[role]} names {override}, which Token Factory retires from Serverless on "
                f"21 December 2026 ({DEPRECATIONS_URL}). Set it to {replacement}, "
                "or unset it to pick from the catalog."
            )
        model_id = override or _first_match(usable, preferences)
        if model_id is None:
            skipped = f" Retired on 21 December 2026, so skipped: {', '.join(retired)}." if retired else ""
            raise ModelSelectionError(
                f"No Nemotron model fits the {role} role (wanted one of: {', '.join(preferences)}). "
                f"Available: {', '.join(catalog) or 'none'}.{skipped} Set {ROLE_ENV[role]} to choose one."
            )
        chosen[role] = model_id
    return chosen


def discover_models(catalog: ModelCatalog) -> dict[str, str]:
    """:func:`pick_models` over ``catalog``, without listing when both overrides are set.

    A model retired on 21 December 2026 is never returned, even if /v1/models still lists it.
    """
    if all(env(name) for name in ROLE_ENV.values()):
        return pick_models([])
    return pick_models(catalog.list_models())


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated USD cost of a call from PRICES_PER_MILLION (unknown models: the dearest tier)."""
    name = _name(model)
    price_in, price_out = next(
        ((cost_in, cost_out) for fragment, cost_in, cost_out in PRICES_PER_MILLION if fragment in name),
        (1.00, 3.00),
    )
    return round((prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000, 6)


class TokenFactory:
    """Client for Nebius Token Factory's OpenAI-compatible API.

    ``http`` lets callers inject an ``httpx.Client`` (tests use ``httpx.MockTransport``).
    The key only ever goes into the Authorization header.
    """

    pick_models = staticmethod(pick_models)

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        http: httpx.Client | None = None,
        *,
        timeout: float = 60.0,
        retry_delay: float = 1.0,
    ) -> None:
        if not api_key:
            raise ValueError(f"TokenFactory needs an API key ({KEY_ENV}).")
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retry_delay = retry_delay
        self._http = http if http is not None else httpx.Client()
        self._owns_http = http is None

    def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        purpose: str = "chat",
        thinking: bool = True,
    ) -> ChatResult:
        """Run one chat completion (POST /chat/completions) and return the final answer.

        ``purpose`` labels error messages; ``thinking=False`` asks the chat template to
        skip reasoning. Raises ServiceError on failure.
        """
        payload: dict[str, object] = {
            "model": model,
            "messages": [dict(message) for message in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if not thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        unanswered: list[str] = []
        data, latency_ms = self._request("POST", "/chat/completions", purpose, payload, unanswered)
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ServiceError(f"{SERVICE} ({purpose}) sent an unexpected response shape.",
                               unanswered=[*unanswered, "unexpected response"]) from None
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}  # a reply without usable counts is still an answer
        return ChatResult(
            text=strip_reasoning(str(content)),
            prompt_tokens=_count(usage.get("prompt_tokens")),
            completion_tokens=_count(usage.get("completion_tokens")),
            latency_ms=latency_ms,
            model=str(data.get("model") or model),
            finish_reason=str(choice.get("finish_reason") or ""),
            unanswered=tuple(unanswered),
        )

    def list_models(self) -> list[str]:
        """Model ids visible to this key (GET /models), sorted."""
        data, _ = self._request("GET", "/models", "model list", None)
        try:
            return sorted({str(item["id"]) for item in data["data"]})
        except (KeyError, TypeError):
            raise ServiceError(f"{SERVICE} (model list) sent an unexpected response shape.") from None

    def close(self) -> None:
        """Close the HTTP client if this instance created it."""
        if self._owns_http:
            self._http.close()

    def _request(
        self, method: str, path: str, purpose: str, payload: Mapping[str, object] | None,
        unanswered: list[str] | None = None,
    ) -> tuple[Any, int]:
        """Send one request to the API with this client's settings."""
        return request_json(
            self._http, method, self.base_url + path, service=f"{SERVICE} ({purpose})",
            api_key=self._api_key, key_env=KEY_ENV, timeout=self.timeout,
            retry_delay=self.retry_delay, payload=payload, unanswered=unanswered,
        )
