"""Check the Nebius Token Factory account from the command line.

Lists the NVIDIA Nemotron models visible to the key, then sends one tiny chat
request to each chosen model and prints latency and token usage. The key is read
from NEBIUS_API_KEY and never printed. Standard library only, so it runs with
any Python 3.9+.

Usage: scripts/with-keys.sh python3 scripts/probe_token_factory.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("CONFIDANT_BASE_URL", "https://api.tokenfactory.nebius.com/v1")


def call(path: str, body: dict | None = None) -> dict:
    """GET (no body) or POST JSON to the Token Factory API and return the JSON reply."""
    key = os.environ.get("NEBIUS_API_KEY", "")
    if not key:
        sys.exit("NEBIUS_API_KEY is not set (run through scripts/with-keys.sh)")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method="POST" if body is not None else "GET",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        sys.exit(f"HTTP {exc.code} on {path}: {detail}")


# Nemotron models that Token Factory retires from Serverless on 21 December 2026, by lower-cased name without
# "-serverless", with the replacement Nebius recommends: the Nemotron rows of confidant.llm.DEPRECATED_MODELS,
# repeated because this script uses the standard library only (a test keeps the two in step).
# https://docs.tokenfactory.nebius.com/model-deprecations-december-2026
RETIRED = {
    "nemotron-3-super-120b-a12b": "nvidia/Nemotron-3.5-Super-VL",
    "nemotron-3-ultra-550b-a55b": "nvidia/Nemotron-3.5-Super-VL",
    "nvidia-nemotron-3-nano-30b-a3b": "nvidia/Nemotron-3_5-Lightning",
    "nemotron-3-nano-30b-a3b": "nvidia/Nemotron-3_5-Lightning",
}
# What Confidant picks first for each role (confidant.llm): Nemotron 3.5 Super VL answers, Lightning routes.
REASON = ("nemotron-3.5-super-vl", "nemotron-3_5-super-vl", "nemotron-3.5-super", "nemotron-3_5-super")
FAST = ("nemotron-3_5-lightning", "nemotron-3.5-lightning")


def _name(model_id: str) -> str:
    """Lower-cased model name: the part of the id after the last "/"."""
    return model_id.rsplit("/", 1)[-1].lower()


def _replacement(model_id: str) -> str | None:
    """The recommended replacement when ``model_id`` is retired on 21 December 2026, else None."""
    return RETIRED.get(_name(model_id).removesuffix("-serverless"))


def _first(ids: list[str], keywords: tuple[str, ...]) -> str | None:
    """The first id, in sorted order, whose name holds the first keyword that matches any of ``ids``."""
    return next((i for keyword in keywords for i in ids if keyword in _name(i)), None)


def main() -> None:
    """List the Nemotron models, mark the retired ones, and ping the supported reasoning and fast candidates."""
    ids = sorted(m.get("id", "") for m in call("/models").get("data", []))
    nemotron = [i for i in ids if "nemotron" in i.lower()]
    supported = [i for i in nemotron if not _replacement(i) and "omni" not in _name(i) and "kvoff" not in _name(i)]
    print(f"{len(ids)} models visible, {len(nemotron)} Nemotron:")
    for model_id in nemotron:
        replacement = _replacement(model_id)
        print("  ", model_id + (f"  (retired on 21 December 2026; replacement: {replacement})" if replacement else ""))
    reason = os.environ.get("CONFIDANT_MODEL_REASON") or _first(supported, REASON)
    fast = os.environ.get("CONFIDANT_MODEL_FAST") or _first(supported, FAST)
    for role, model_id in (("reason", reason), ("fast", fast)):
        if not model_id:
            print(f"{role}: no supported Nemotron 3.5 model listed")
            continue
        started = time.monotonic()
        reply = call("/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 512,
            "temperature": 0,
        })
        elapsed = int((time.monotonic() - started) * 1000)
        usage = reply.get("usage", {})
        message = (reply.get("choices") or [{}])[0].get("message", {})
        text = message.get("content") or ""
        thinking = "yes" if (message.get("reasoning_content") or "<think>" in text) else "no"
        print(f"{role}: {model_id} -> {text.strip()[-60:]!r} in {elapsed} ms, "
              f"{usage.get('prompt_tokens')} in / {usage.get('completion_tokens')} out tokens, "
              f"reasoning trace: {thinking}")


if __name__ == "__main__":
    main()
