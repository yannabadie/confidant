"""The web app's start-up mode around the Token Factory retirements of 21 December 2026.

On that day Nemotron 3 Ultra, Super and Nano 30B-A3B leave Token Factory Serverless, and requests sent to them are
not rerouted (https://docs.tokenfactory.nebius.com/model-deprecations-december-2026). Without a key, the hosted
demo replays the turns recorded live on 28 October 2026 with two of those models: replay must make no call at
all. With a key, the app goes live on the replacements Nebius recommends, or stays in replay; never live on a
retired model.
"""
from __future__ import annotations

import importlib
import socket

import pytest

from confidant.llm import DEPRECATED_MODELS, TokenFactory

REPLACEMENTS = {"reason": "nvidia/Nemotron-3.5-Super-VL", "fast": "nvidia/Nemotron-3_5-Lightning"}


def _app():
    """The Gradio app module (imported before any socket is refused)."""
    return importlib.import_module("app")


def refuse_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """From now on, opening a socket fails the test."""
    def refuse(*args: object, **kwargs: object) -> object:
        raise AssertionError("a network connection was attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(autouse=True)
def no_keys_or_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test sets the key and overrides it needs."""
    for name in ("NEBIUS_API_KEY", "TAVILY_API_KEY", "CONFIDANT_MODEL_REASON", "CONFIDANT_MODEL_FAST"):
        monkeypatch.delenv(name, raising=False)


def test_without_a_key_the_demo_script_replays_and_opens_no_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _app()
    refuse_connections(monkeypatch)
    runtime = app.build_runtime()
    assert runtime.mode == "replay" and runtime.llm is None and runtime.search is None
    # The header names the models that wrote the recording; it is history, not a model in use.
    assert runtime.models == app.recorded_models(runtime.replay)
    engine = app.Engine(runtime)
    try:
        views = [engine.ask(prompt) for prompt, _ in app.DEMO_SCRIPT]
    finally:
        engine.close()
    assert [view.mode for view in views] == ["replay"] * len(app.DEMO_SCRIPT)
    replayed = [call for view in views for call in view.outbound if call.provider != "tavily"]
    assert replayed and all(call.mode == "replay" for call in replayed)


def test_with_a_key_the_app_goes_live_on_the_replacements_never_on_a_retired_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    listed: list[str] = []
    monkeypatch.setattr(TokenFactory, "list_models", lambda self: list(listed))
    refuse_connections(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")

    listed[:] = list(DEPRECATED_MODELS)  # what /v1/models may still list: the retired models only
    runtime = app.build_runtime()
    assert runtime.mode == "replay" and runtime.llm is None
    assert "Retired on 21 December 2026, so skipped" in runtime.reason

    listed[:] = [*DEPRECATED_MODELS, *REPLACEMENTS.values()]
    runtime = app.build_runtime()
    try:
        assert runtime.mode == "live" and runtime.models == REPLACEMENTS
    finally:
        runtime.llm.close()

    monkeypatch.setenv("CONFIDANT_MODEL_REASON", "nvidia/Nemotron-3-Ultra-550b-a55b")
    runtime = app.build_runtime()
    assert runtime.mode == "replay" and "CONFIDANT_MODEL_REASON names" in runtime.reason
