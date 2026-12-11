"""Check the Nebius Token Factory account from the command line.

Lists the NVIDIA Nemotron models visible to the key, then sends one tiny chat
request to each chosen model and prints latency and token usage. The key is read
from NEBIUS_API_KEY and never printed. Standard library only, so it runs with
any Python 3.9+.

No request names a model that Token Factory retires on 21 December 2026: the list
is Confidant's own (confidant/deprecations.py, loaded on its own), and
CONFIDANT_MODEL_REASON or CONFIDANT_MODEL_FAST naming one is refused before
anything is sent.

Usage: scripts/with-keys.sh python3 scripts/probe_token_factory.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import ModuleType

BASE = os.environ.get("CONFIDANT_BASE_URL", "https://api.tokenfactory.nebius.com/v1")
ROLE_ENV = {"reason": "CONFIDANT_MODEL_REASON", "fast": "CONFIDANT_MODEL_FAST"}


def _load_deprecations() -> ModuleType:
    """confidant/deprecations.py, loaded on its own: the models retired on 21 December 2026, as Confidant
    lists them (that file uses the standard library only; importing the package would need its dependencies)."""
    path = Path(__file__).resolve().parent.parent / "confidant" / "deprecations.py"
    spec = importlib.util.spec_from_file_location("confidant_deprecations", path)
    if spec is None or spec.loader is None:
        sys.exit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DEPRECATIONS = _load_deprecations()


def call(path: str, body: dict | None = None) -> dict:
    """GET (no body) or POST JSON to the Token Factory API and return the JSON reply.

    A body naming a model retired on 21 December 2026 is refused before anything is sent.
    """
    refusal = DEPRECATIONS.retired_refusal(str(body.get("model", "")), f"The request to {path}") if body else None
    if refusal:
        sys.exit(f"{refusal} Nothing was sent.")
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


# What Confidant picks first for each role (confidant.llm): Nemotron 3.5 Super VL answers, Lightning routes.
REASON = ("nemotron-3.5-super-vl", "nemotron-3_5-super-vl", "nemotron-3.5-super", "nemotron-3_5-super")
FAST = ("nemotron-3_5-lightning", "nemotron-3.5-lightning")


def _name(model_id: str) -> str:
    """Lower-cased model name: the part of the id after the last "/"."""
    return model_id.rsplit("/", 1)[-1].lower()


def _replacement(model_id: str) -> str | None:
    """The recommended replacement when ``model_id`` is retired on 21 December 2026, else None."""
    return DEPRECATIONS.retired_replacement(model_id)


def _first(ids: list[str], keywords: tuple[str, ...]) -> str | None:
    """The first id, in sorted order, whose name holds the first keyword that matches any of ``ids``."""
    return next((i for keyword in keywords for i in ids if keyword in _name(i)), None)


def main() -> None:
    """List the Nemotron models, mark the retired ones, and ping the supported reasoning and fast candidates.

    A pin (CONFIDANT_MODEL_REASON, CONFIDANT_MODEL_FAST) naming a retired model is refused before any request.
    """
    pins = {role: os.environ.get(variable, "").strip() for role, variable in ROLE_ENV.items()}
    for role, variable in ROLE_ENV.items():
        refusal = DEPRECATIONS.retired_refusal(pins[role], variable, alternative="unset it to pick from the catalog")
        if refusal:
            sys.exit(f"{refusal} Nothing was sent.")
    ids = sorted(m.get("id", "") for m in call("/models").get("data", []))
    nemotron = [i for i in ids if "nemotron" in i.lower()]
    supported = [i for i in nemotron if not _replacement(i) and "omni" not in _name(i) and "kvoff" not in _name(i)]
    print(f"{len(ids)} models visible, {len(nemotron)} Nemotron:")
    for model_id in nemotron:
        replacement = _replacement(model_id)
        print("  ", model_id + (f"  (retired on 21 December 2026; replacement: {replacement})" if replacement else ""))
    reason = pins["reason"] or _first(supported, REASON)
    fast = pins["fast"] or _first(supported, FAST)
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
