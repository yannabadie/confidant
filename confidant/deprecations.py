"""Models that Nebius Token Factory retires from Serverless on 21 December 2026.

The one list of them, with the replacement Nebius recommends for each, and the check that every way of naming a
model goes through before a request leaves: model selection and the Token Factory client (confidant.llm), the
assistant, and the scripts. Requests sent to a retired id are not rerouted, and /v1/models may still list one.

Standard library only, with no import from the rest of the package: scripts/probe_token_factory.py loads this file
on its own, so the probe still runs on any Python 3.9+ without Confidant's dependencies.
"""
from __future__ import annotations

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
SERVERLESS_SUFFIX = "-serverless"


def base_name(model_id: str) -> str:
    """Lower-cased model name (the part of the id after the last "/") without a trailing "-serverless"."""
    return model_id.rsplit("/", 1)[-1].lower().removesuffix(SERVERLESS_SUFFIX)


# Retired model names, with and without the "NVIDIA-" prefix (the October 2026 catalog listed
# Nemotron 3 Nano 30B-A3B both ways), mapped to the replacement Nebius recommends.
_RETIRED_NAMES = {
    name: replacement
    for model_id, replacement in DEPRECATED_MODELS.items()
    for name in (base_name(model_id), base_name(model_id).removeprefix("nvidia-"))
}


def retired_replacement(model_id: str) -> str | None:
    """The replacement Nebius recommends when ``model_id`` is retired on 21 December 2026, else None.

    Matched on the model name whatever its letter case, its organisation prefix or a "-serverless" suffix.
    """
    return _RETIRED_NAMES.get(base_name(model_id))


def retired_refusal(model_id: str, where: str, *, alternative: str = "") -> str | None:
    """Why ``where`` (a variable, an option, a request) may not name ``model_id``, or None when it may.

    ``alternative`` is offered after the replacement, such as "unset it to pick from the catalog".
    """
    replacement = retired_replacement(model_id)
    if replacement is None:
        return None
    instead = f"use {replacement} instead" + (f", or {alternative}" if alternative else "")
    return (f"{where} names {model_id}, which Token Factory retires from Serverless on 21 December 2026 and "
            f"does not reroute ({DEPRECATIONS_URL}): {instead}.")
