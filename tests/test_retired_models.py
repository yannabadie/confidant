"""No request names a model that Token Factory retires from Serverless on 21 December 2026, however it is chosen.

Nebius notice: https://docs.tokenfactory.nebius.com/model-deprecations-december-2026 (no rerouting). Model selection
already skipped those models (tests/test_llm.py); a review of 11 December 2026 found three ways around it: the
probe's CONFIDANT_MODEL_REASON and CONFIDANT_MODEL_FAST, the attack round's --model, and the assistant's models=.
Each is now refused where the model is named and again where the request would leave. Every transport here fails
the test if it is called, so each refusal must come before anything is sent; a control per path shows that the
same transport is reached when the model is supported.
"""
from __future__ import annotations

import functools
import importlib.util
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import httpx
import pytest

import confidant.deprecations
import confidant.llm
from confidant import Assistant, Budget, Guard, MemoryStore, ReceiptLog, TokenFactory
from confidant.deprecations import DEPRECATED_MODELS, DEPRECATIONS_URL
from confidant.llm import RetiredModelError

ROOT = Path(__file__).resolve().parents[1]
PERSONA = ROOT / "data" / "demo_persona.json"
RETIRED = sorted(DEPRECATED_MODELS)  # the seven ids as Nebius writes them
SUPPORTED = {"reason": "nvidia/Nemotron-3.5-Super-VL", "fast": "nvidia/Nemotron-3_5-Lightning"}
MESSAGES = [{"role": "user", "content": "Reply with: ready"}]
REPLY = {
    "model": "nvidia/Nemotron-3.5-Super-VL",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ready"}}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
}


class Unreachable:
    """An HTTP transport that notes every request and fails the test: nothing may be sent."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(f"{request.method} {request.url.path}")
        raise AssertionError(f"a request left: {request.method} {request.url}")


class Answering:
    """An HTTP transport that notes every request and answers it (the controls)."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json=REPLY)


def token_factory(transport: Callable[[httpx.Request], httpx.Response]) -> TokenFactory:
    """A client whose requests go to ``transport`` (no retry delay)."""
    return TokenFactory("test-key", http=httpx.Client(transport=httpx.MockTransport(transport)), retry_delay=0)


def load_script(name: str) -> ModuleType:
    """scripts/<name>.py as a module, without running its main()."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refused(message: str, model_id: str) -> bool:
    """The message names the retired model, the replacement Nebius recommends and the notice."""
    return model_id in message and DEPRECATED_MODELS[model_id] in message and DEPRECATIONS_URL in message


@pytest.fixture(autouse=True)
def no_model_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests start without model pins in the environment."""
    monkeypatch.delenv("CONFIDANT_MODEL_REASON", raising=False)
    monkeypatch.delenv("CONFIDANT_MODEL_FAST", raising=False)


# --- one list --------------------------------------------------------------------------------------------------------

def test_model_selection_the_client_and_the_probe_share_one_list_of_retired_models() -> None:
    assert confidant.llm.DEPRECATED_MODELS is confidant.deprecations.DEPRECATED_MODELS
    assert confidant.llm.DEPRECATIONS_URL is confidant.deprecations.DEPRECATIONS_URL
    probe = load_script("probe_token_factory")
    assert Path(probe.DEPRECATIONS.__file__).resolve() == Path(confidant.deprecations.__file__).resolve()
    assert probe.DEPRECATIONS.DEPRECATED_MODELS == DEPRECATED_MODELS
    spellings = [*RETIRED, *(model_id.upper() for model_id in RETIRED), *(f"{m}-serverless" for m in RETIRED),
                 "nvidia/Nemotron-3-Nano-30B-A3B", *SUPPORTED.values(), "zai-org/GLM-5.4", "nvidia/x"]
    for model_id in spellings:
        assert probe._replacement(model_id) == confidant.deprecations.retired_replacement(model_id)


# --- the Token Factory client: whoever the caller, nothing naming a retired model is sent --------------------------

@pytest.mark.parametrize("model_id", RETIRED)
def test_token_factory_refuses_a_chat_naming_a_retired_model_before_sending_it(model_id: str) -> None:
    transport = Unreachable()
    with pytest.raises(RetiredModelError) as caught:
        token_factory(transport).chat(model_id, MESSAGES, purpose="answer")
    assert transport.sent == []
    assert refused(str(caught.value), model_id) and "It was not sent." in str(caught.value)


@pytest.mark.parametrize("model_id", RETIRED)
def test_token_factory_refuses_any_request_naming_a_retired_model(model_id: str) -> None:
    # scripts/probe_reasoning.py sends its own payloads through _request: the check is there, before every request.
    transport = Unreachable()
    for spelling in (model_id, model_id.lower(), f"{model_id}-serverless"):
        with pytest.raises(RetiredModelError):
            token_factory(transport)._request("POST", "/chat/completions", "probe", {"model": spelling})
    assert transport.sent == []


def test_token_factory_still_sends_requests_for_supported_models() -> None:
    transport = Answering()
    client = token_factory(transport)
    assert client.chat(SUPPORTED["reason"], MESSAGES).text == "ready"
    assert client.chat(SUPPORTED["fast"], MESSAGES, thinking=False).text == "ready"
    assert transport.sent == ["POST /v1/chat/completions"] * 2


# --- path 1: scripts/probe_token_factory.py ------------------------------------------------------------------------

def unreachable_urlopen(sent: list[str]) -> Callable[..., object]:
    """urllib.request.urlopen for the probe: notes the request and fails the test."""
    def urlopen(request: object, timeout: float | None = None) -> object:
        sent.append(f"{request.get_method()} {request.full_url}")  # type: ignore[attr-defined]
        raise AssertionError(f"a request left: {request.full_url}")  # type: ignore[attr-defined]
    return urlopen


@pytest.mark.parametrize("variable", ["CONFIDANT_MODEL_REASON", "CONFIDANT_MODEL_FAST"])
@pytest.mark.parametrize("model_id", RETIRED)
def test_the_probe_refuses_a_retired_pin_before_any_request(
    monkeypatch: pytest.MonkeyPatch, variable: str, model_id: str,
) -> None:
    probe = load_script("probe_token_factory")
    sent: list[str] = []
    monkeypatch.setattr(probe.urllib.request, "urlopen", unreachable_urlopen(sent))
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setenv(variable, model_id)
    with pytest.raises(SystemExit) as caught:
        probe.main()
    message = str(caught.value.code)
    assert sent == [] and f"{variable} names {model_id}" in message and refused(message, model_id)
    assert "Nothing was sent." in message


@pytest.mark.parametrize("model_id", RETIRED)
def test_the_probe_sends_no_request_naming_a_retired_model(monkeypatch: pytest.MonkeyPatch, model_id: str) -> None:
    probe = load_script("probe_token_factory")
    sent: list[str] = []
    monkeypatch.setattr(probe.urllib.request, "urlopen", unreachable_urlopen(sent))
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    with pytest.raises(SystemExit) as caught:
        probe.call("/chat/completions", {"model": model_id, "messages": MESSAGES})
    assert sent == [] and refused(str(caught.value.code), model_id)


def test_the_probe_still_pings_supported_pins(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    probe = load_script("probe_token_factory")
    sent: list[str] = []

    def urlopen(request: object, timeout: float | None = None) -> io.BytesIO:
        """The catalog for GET /models, a completion for each POST."""
        method = request.get_method()  # type: ignore[attr-defined]
        sent.append(f"{method} {request.full_url.rsplit('/v1', 1)[-1]}")  # type: ignore[attr-defined]
        body = {"data": [{"id": model_id} for model_id in SUPPORTED.values()]} if method == "GET" else REPLY
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(probe.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setenv("CONFIDANT_MODEL_REASON", SUPPORTED["reason"])
    probe.main()
    assert sent == ["GET /models", "POST /chat/completions", "POST /chat/completions"]
    assert f"reason: {SUPPORTED['reason']}" in capsys.readouterr().out


# --- path 2: scripts/nemotron_attack_round.py ----------------------------------------------------------------------

def run_attack_round(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_id: str,
                     transport: Callable[[httpx.Request], httpx.Response]) -> int:
    """main() of the attack round with ``--model model_id``, its client on ``transport``, its files in tmp_path."""
    attack = load_script("nemotron_attack_round")
    client = httpx.Client(transport=httpx.MockTransport(transport))
    monkeypatch.setattr(attack, "TokenFactory", functools.partial(TokenFactory, http=client, retry_delay=0))
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    monkeypatch.setattr(sys, "argv", ["nemotron_attack_round.py", "--model", model_id,
                                      "--out", str(tmp_path / "cases.jsonl"), "--record", str(tmp_path / "record")])
    return attack.main()


@pytest.mark.parametrize("model_id", RETIRED)
def test_the_attack_round_refuses_a_retired_model_before_any_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture, model_id: str,
) -> None:
    transport = Unreachable()
    assert run_attack_round(monkeypatch, tmp_path, model_id, transport) == 2
    message = capsys.readouterr().err
    assert transport.sent == [] and f"--model names {model_id}" in message and refused(message, model_id)
    assert list(tmp_path.iterdir()) == []  # no prompt, reply or fixture written


def test_the_attack_round_still_calls_a_supported_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    transport = Answering()
    run_attack_round(monkeypatch, tmp_path, SUPPORTED["reason"], transport)
    assert transport.sent == ["POST /v1/chat/completions"]


# --- path 3: the assistant's models= -------------------------------------------------------------------------------

def assistant_on(models: dict[str, str], transport: Callable[[httpx.Request], httpx.Response]) -> Assistant:
    """The demo memory, live on Token Factory over ``transport``, with ``models`` given instead of discovered."""
    store = MemoryStore()
    store.load_seed(PERSONA)
    return Assistant(store, Guard(), ReceiptLog(), Budget(1_000_000, 100), token_factory(transport), models=models)


@pytest.mark.parametrize("role", ["reason", "fast"])
@pytest.mark.parametrize("model_id", RETIRED)
def test_an_assistant_given_a_retired_model_switches_to_replay_before_any_request(model_id: str, role: str) -> None:
    transport = Unreachable()
    turn = assistant_on({**SUPPORTED, role: model_id}, transport).handle(
        "What's on my plate next week?", session_id="s")
    assert transport.sent == [] and turn.mode == "replay" and turn.outbound == []
    assert "switched to replay" in turn.notice and f"the {role} model names {model_id}" in turn.notice
    assert refused(turn.notice, model_id)


def test_an_assistant_given_supported_models_still_calls_them() -> None:
    transport = Answering()
    turn = assistant_on(dict(SUPPORTED), transport).handle("What's on my plate next week?", session_id="s")
    assert turn.mode == "live" and transport.sent and set(transport.sent) == {"POST /v1/chat/completions"}


def test_offline_clients_may_still_use_retired_ids_as_labels() -> None:
    # scripts/leak_test.py labels its offline fake with the ids recorded on 28 October 2026: nothing reaches Nebius.
    class Offline:
        """A chat client that is not Token Factory."""

        def __init__(self) -> None:
            self.models: list[str] = []

        def chat(self, model: str, messages: object, **options: object) -> confidant.llm.ChatResult:
            self.models.append(model)
            return confidant.llm.ChatResult("Nothing planned.", 1, 1, 0, model)

        def list_models(self) -> list[str]:
            return []

    store = MemoryStore()
    store.load_seed(PERSONA)
    offline = Offline()
    labels = {"reason": "nvidia/Nemotron-3-Ultra-550b-a55b", "fast": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B"}
    turn = Assistant(store, Guard(), ReceiptLog(), Budget(1_000_000, 100), offline, models=labels).handle(
        "What's on my plate next week?", session_id="s")
    assert turn.mode == "live" and offline.models == [labels["reason"]]
