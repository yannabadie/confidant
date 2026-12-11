"""TokenFactory over a mocked transport, reasoning-trace stripping and model selection."""
from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from confidant.llm import (
    DEFAULT_BASE_URL,
    DEPRECATED_MODELS,
    ModelSelectionError,
    TokenFactory,
    discover_models,
    estimate_cost,
    pick_models,
    strip_reasoning,
)
from confidant.net import ServiceError

KEY = "test-key"
MESSAGES = [{"role": "user", "content": "Reply with: ready"}]
# A catalog as /v1/models may list it before 21 December 2026: the seven serverless ids
# retired that day (with -serverless and other spellings) next to their replacements.
CATALOG = [
    "google/gemma-3-27b-it",
    "MiniMaxAI/MiniMax-M3",
    "NousResearch/Hermes-4-405B",
    "nvidia/Nemotron-3-Ultra-550b-a55b", "nvidia/Nemotron-3-Ultra-550b-a55b-serverless",
    "nvidia/nemotron-3-super-120b-a12b", "nvidia/Nemotron-3-Super-120b-a12b",
    "nvidia/Nemotron-3-Super-120b-a12b-serverless",
    "nvidia/Nemotron-3-Nano-30B-A3B", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B", "nvidia/Nemotron-3-Nano-Omni",
    "nvidia/Nemotron-3.5-Super-VL", "nvidia/Nemotron-3.5-Super-VL-serverless",
    "nvidia/Nemotron-3_5-Lightning", "nvidia/Nemotron-3_5-Lightning-serverless",  # as Token Factory lists it
    "zai-org/GLM-5.2", "zai-org/GLM-5.3-Flash", "zai-org/GLM-5.4",
]

# The seven retired ids as Nebius writes them, and in the other spellings a catalog may use for them.
RETIRED_AS_LISTED = [
    *DEPRECATED_MODELS,
    "nvidia/Nemotron-3-Super-120b-a12b", "nvidia/Nemotron-3-Super-120b-a12b-serverless",
    "nvidia/Nemotron-3-Ultra-550b-a55b-serverless", "nvidia/NEMOTRON-3-ULTRA-550B-A55B",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-serverless", "nvidia/Nemotron-3-Nano-30B-A3B",
    "zai-org/glm-5.2-serverless",
]


def completion(content: str | None, **message: str) -> dict:
    """An OpenAI-style chat completion body."""
    reply = {"role": "assistant", "content": content, **message}
    return {
        "model": "nvidia/Nemotron-3-Ultra-550b-a55b",
        "choices": [{"index": 0, "finish_reason": "stop", "message": reply}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 340, "total_tokens": 352},
    }


def client(handler: Callable[[httpx.Request], httpx.Response]) -> TokenFactory:
    """A TokenFactory whose HTTP calls go to ``handler`` (no retry delay)."""
    return TokenFactory(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), retry_delay=0)


@pytest.fixture(autouse=True)
def no_model_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests start without model overrides in the environment."""
    monkeypatch.delenv("CONFIDANT_MODEL_REASON", raising=False)
    monkeypatch.delenv("CONFIDANT_MODEL_FAST", raising=False)


def test_chat_sends_an_openai_compatible_request_and_reads_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=completion("ready"))

    result = client(handler).chat("nvidia/Nemotron-3-Ultra-550b-a55b", MESSAGES, max_tokens=64,
                                  temperature=0.0, purpose="probe")
    request = seen[0]
    assert str(request.url) == f"{DEFAULT_BASE_URL}/chat/completions" and request.method == "POST"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {"model": "nvidia/Nemotron-3-Ultra-550b-a55b", "messages": MESSAGES,
                                           "max_tokens": 64, "temperature": 0.0}
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("ready", 12, 340)
    assert result.model == "nvidia/Nemotron-3-Ultra-550b-a55b" and result.latency_ms >= 0


def test_reasoning_content_field_is_never_surfaced() -> None:
    body = completion("The answer.", reasoning_content="Private chain of thought about ⟦m7⟧.")
    result = client(lambda request: httpx.Response(200, json=body)).chat("m", MESSAGES)
    assert result.text == "The answer."
    assert result.completion_tokens == 340  # reasoning tokens still count


def test_inline_think_block_is_stripped() -> None:
    body = completion("<think>\nThe user wants a word.\n</think>\n\nready")
    assert client(lambda request: httpx.Response(200, json=body)).chat("m", MESSAGES).text == "ready"


@pytest.mark.parametrize(
    ("raw", "answer"),
    [
        ("<think>a</think>answer", "answer"),
        ("<THINK>a</THINK> <think>b</think> answer", "answer"),
        ("reasoning with no opening tag</think>answer", "answer"),
        ("<think>outer <think>inner</think> still thinking</think> answer", "answer"),
        ("<think>cut off before any answer", ""),
        ("plain answer", "plain answer"),
    ],
)
def test_strip_reasoning_variants(raw: str, answer: str) -> None:
    assert strip_reasoning(raw) == answer


def test_null_content_gives_an_empty_answer_with_the_finish_reason() -> None:
    body = completion(None, reasoning_content="long thoughts")
    body["choices"][0]["finish_reason"] = "length"
    result = client(lambda request: httpx.Response(200, json=body)).chat("m", MESSAGES)
    assert (result.text, result.finish_reason) == ("", "length")


def test_one_retry_on_rate_limit_then_success() -> None:
    replies = iter([httpx.Response(429, json={"error": "slow down"}), httpx.Response(200, json=completion("ok"))])
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return next(replies)

    assert client(handler).chat("m", MESSAGES).text == "ok"
    assert len(calls) == 2


def test_server_errors_fail_after_one_retry() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, text="unavailable")

    with pytest.raises(ServiceError, match=r"server error \(HTTP 503\).*after one retry"):
        client(handler).chat("m", MESSAGES, purpose="answer")
    assert len(calls) == 2


def test_auth_errors_name_the_variable_and_never_the_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}})

    with pytest.raises(ServiceError) as caught:
        client(handler).chat("m", MESSAGES)
    assert "NEBIUS_API_KEY" in str(caught.value) and KEY not in str(caught.value)


def test_other_client_errors_show_a_short_detail_without_the_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": f"max_tokens too large for {KEY}"}})

    with pytest.raises(ServiceError, match=r"HTTP 400\): max_tokens too large for \*\*\*"):
        client(handler).chat("m", MESSAGES)


def test_network_failures_are_retried_then_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(ServiceError, match="could not be reached"):
        client(handler).chat("m", MESSAGES)


def test_unexpected_response_shape_is_a_clear_error() -> None:
    with pytest.raises(ServiceError, match="unexpected response shape"):
        client(lambda request: httpx.Response(200, json={"choices": []})).chat("m", MESSAGES)


def test_list_models_reads_the_catalog() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path.endswith("/v1/models")
        return httpx.Response(200, json={"object": "list", "data": [{"id": i} for i in reversed(CATALOG)]})

    assert client(handler).list_models() == sorted(CATALOG)


def test_pick_models_ranks_the_live_catalog() -> None:
    chosen = pick_models(CATALOG)
    assert chosen == {
        "reason": "nvidia/Nemotron-3.5-Super-VL",
        "fast": "nvidia/Nemotron-3_5-Lightning",
    }
    assert TokenFactory.pick_models(CATALOG) == chosen


def test_the_retired_models_and_their_replacements_are_those_nebius_lists() -> None:
    # https://docs.tokenfactory.nebius.com/model-deprecations-december-2026, read on 11 December 2026.
    assert DEPRECATED_MODELS == {
        "google/gemma-3-27b-it": "zai-org/GLM-5.3-Flash",
        "MiniMaxAI/MiniMax-M3": "nvidia/Nemotron-3.5-Super-VL",
        "NousResearch/Hermes-4-405B": "zai-org/GLM-5.3-Flash",
        "nvidia/nemotron-3-super-120b-a12b": "nvidia/Nemotron-3.5-Super-VL",
        "nvidia/Nemotron-3-Ultra-550b-a55b": "nvidia/Nemotron-3.5-Super-VL",
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B": "nvidia/Nemotron-3_5-Lightning",
        "zai-org/GLM-5.2": "zai-org/GLM-5.4",
    }


def test_the_probe_script_marks_the_same_nemotron_models_as_retired() -> None:
    # scripts/probe_token_factory.py uses the standard library only, so it keeps its own copy of the Nemotron rows.
    path = Path(__file__).resolve().parents[1] / "scripts" / "probe_token_factory.py"
    spec = importlib.util.spec_from_file_location("probe_token_factory", path)
    assert spec is not None and spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    for model_id, replacement in DEPRECATED_MODELS.items():
        if "nemotron" in model_id.lower():
            assert probe._replacement(model_id) == replacement
    assert all(probe._replacement(m) for m in RETIRED_AS_LISTED if "nemotron" in m.lower())  # other spellings too
    assert probe._replacement("nvidia/Nemotron-3.5-Super-VL") is None
    listed = ["nvidia/Nemotron-3.5-Super-VL", "nvidia/Nemotron-3_5-Lightning"]
    assert (probe._first(listed, probe.REASON), probe._first(listed, probe.FAST)) == tuple(listed)


def test_discover_models_never_returns_a_retired_model_while_the_catalog_still_lists_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"object": "list", "data": [{"id": i} for i in CATALOG]})

    chosen = discover_models(client(handler))
    assert chosen == {"reason": "nvidia/Nemotron-3.5-Super-VL", "fast": "nvidia/Nemotron-3_5-Lightning"}
    assert set(chosen.values()).isdisjoint([*RETIRED_AS_LISTED, *DEPRECATED_MODELS])


def test_each_role_falls_back_on_the_other_supported_model_never_on_a_retired_one() -> None:
    assert pick_models([*RETIRED_AS_LISTED, "nvidia/Nemotron-3_5-Lightning"]) == {
        "reason": "nvidia/Nemotron-3_5-Lightning", "fast": "nvidia/Nemotron-3_5-Lightning",
    }
    assert pick_models([*RETIRED_AS_LISTED, "nvidia/Nemotron-3.5-Super-VL-serverless"]) == {
        "reason": "nvidia/Nemotron-3.5-Super-VL-serverless", "fast": "nvidia/Nemotron-3.5-Super-VL-serverless",
    }
    # Discovery stays dynamic: another Nemotron 3.5 model of the catalog is taken when the two above are gone.
    assert pick_models([*RETIRED_AS_LISTED, "nvidia/Nemotron-3_5-Super-120B-A12B"]) == {
        "reason": "nvidia/Nemotron-3_5-Super-120B-A12B", "fast": "nvidia/Nemotron-3_5-Super-120B-A12B",
    }


def test_with_only_other_models_listed_no_role_falls_back_on_a_retired_one() -> None:
    others = ["zai-org/GLM-5.3-Flash", "zai-org/GLM-5.4", "Qwen/Qwen3.8-27B", "nvidia/Nemotron-3-Nano-Omni",
              "nvidia/llama-nemotron-embed-1b-v2"]
    with pytest.raises(ModelSelectionError) as caught:
        pick_models([*RETIRED_AS_LISTED, *others])
    message = str(caught.value)
    assert "Retired on 21 December 2026, so skipped" in message and "nvidia/Nemotron-3-Ultra-550b-a55b" in message
    with pytest.raises(ModelSelectionError):
        pick_models(RETIRED_AS_LISTED)


def test_pick_models_takes_vl_models_now_but_skips_variants_and_models_that_do_not_chat() -> None:
    # Every id holding "vl" was skipped until December 2026. Nemotron 3.5 Super VL now replaces Nemotron 3 Ultra
    # and Super, so "vl" no longer excludes a model; omni and kvoff variants, and models that do not chat, still do.
    ids = ["Nemotron-3.5-Super-VL", "Nemotron-3.5-Super-VL-kvoff", "Nemotron-3-Nano-Omni",
           "nemotron-3_5-lightning-embed", "nemotron-3_5-lightning-guard", "nemotron-3_5-lightning-rerank",
           "nemotron-3_5-lightning-reward"]
    assert pick_models(ids) == {"reason": "Nemotron-3.5-Super-VL", "fast": "Nemotron-3.5-Super-VL"}
    assert pick_models(["Nemotron-3.5-Super-VL-kvoff", "nemotron-3_5-lightning"]) == {
        "reason": "nemotron-3_5-lightning", "fast": "nemotron-3_5-lightning",
    }


def test_environment_overrides_win_and_empty_values_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONFIDANT_MODEL_REASON", "custom/reasoner")
    monkeypatch.setenv("CONFIDANT_MODEL_FAST", "")
    assert pick_models(CATALOG)["reason"] == "custom/reasoner"
    assert pick_models(CATALOG)["fast"] == "nvidia/Nemotron-3_5-Lightning"


@pytest.mark.parametrize(("variable", "retired", "replacement"), [
    ("CONFIDANT_MODEL_REASON", "nvidia/Nemotron-3-Ultra-550b-a55b-serverless", "nvidia/Nemotron-3.5-Super-VL"),
    ("CONFIDANT_MODEL_FAST", "nvidia/nvidia-nemotron-3-nano-30b-a3b", "nvidia/Nemotron-3_5-Lightning"),
])
def test_an_override_naming_a_retired_model_is_refused(
    monkeypatch: pytest.MonkeyPatch, variable: str, retired: str, replacement: str,
) -> None:
    monkeypatch.setenv(variable, retired)
    with pytest.raises(ModelSelectionError) as caught:
        pick_models(CATALOG)
    message = str(caught.value)
    assert variable in message and retired in message and replacement in message and "21 December 2026" in message


def test_retired_overrides_are_refused_without_listing_the_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    class Unlisted:
        """A catalog that must not be read: both roles are set by the environment."""

        def list_models(self) -> list[str]:
            """Never called."""
            raise AssertionError("the catalog was listed")

    monkeypatch.setenv("CONFIDANT_MODEL_REASON", "nvidia/Nemotron-3.5-Super-VL")
    monkeypatch.setenv("CONFIDANT_MODEL_FAST", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B")
    with pytest.raises(ModelSelectionError, match="CONFIDANT_MODEL_FAST names nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B"):
        discover_models(Unlisted())


def test_no_matching_model_lists_what_is_available() -> None:
    with pytest.raises(ModelSelectionError) as caught:
        pick_models(["meta/llama-3.3-70b", "nvidia/Nemotron-3-Nano-Omni"])
    message = str(caught.value)
    assert "reason role" in message and "meta/llama-3.3-70b" in message and "CONFIDANT_MODEL_REASON" in message


def test_discover_models_lists_only_when_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    class Catalog:
        """A model catalog that counts how often it is listed."""

        calls = 0

        def list_models(self) -> list[str]:
            """The test catalog."""
            Catalog.calls += 1
            return CATALOG

    assert discover_models(Catalog())["reason"] == "nvidia/Nemotron-3.5-Super-VL"
    monkeypatch.setenv("CONFIDANT_MODEL_REASON", "a/ultra")
    monkeypatch.setenv("CONFIDANT_MODEL_FAST", "a/nano")
    assert discover_models(Catalog()) == {"reason": "a/ultra", "fast": "a/nano"}
    assert Catalog.calls == 1


def test_cost_estimates_follow_the_model_tier() -> None:
    assert estimate_cost("nvidia/Nemotron-3-Ultra-550b-a55b", 1_000_000, 0) == 1.0
    assert estimate_cost("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B", 1_000_000, 1_000_000) == pytest.approx(0.30)
    assert estimate_cost("nvidia/Llama-3_1-Nemotron-Ultra-253B-v1", 0, 1_000_000) == pytest.approx(1.80)
    assert estimate_cost("unknown/model", 1_000_000, 0) == 1.0


def test_a_key_is_required() -> None:
    with pytest.raises(ValueError, match="NEBIUS_API_KEY"):
        TokenFactory("")


def test_thinking_off_asks_the_chat_template_to_skip_reasoning() -> None:
    # Nemotron 3 on Token Factory reads chat_template_kwargs.enable_thinking (probe of 28 Oct 2026).
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=completion('{"intent": "answer"}'))

    tf = client(handler)
    tf.chat("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B", MESSAGES, purpose="route", thinking=False)
    tf.chat("nvidia/Nemotron-3-Ultra-550b-a55b", MESSAGES, purpose="answer")
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in seen[1]


def test_a_reply_cut_off_at_max_tokens_is_marked_truncated() -> None:
    # An unfinished trace has no tags to strip: the flag is how a caller knows not to use the text.
    body = completion("The user wants a daily brief for the next 7 days")
    body["choices"][0]["finish_reason"] = "length"
    result = client(lambda request: httpx.Response(200, json=body)).chat("m", MESSAGES)
    assert result.truncated and result.text.startswith("The user wants")
    assert not client(lambda request: httpx.Response(200, json=completion("ready"))).chat("m", MESSAGES).truncated


def test_the_lightning_fallback_matches_the_id_token_factory_lists() -> None:
    """Token Factory lists Nemotron 3.5 Lightning as nvidia/Nemotron-3_5-Lightning (outside review, 28 Oct: the
    fallback was spelt nemotron-3.5-lightning and could never match)."""
    chosen = pick_models(["nvidia/Nemotron-3.5-Super-VL", "nvidia/Nemotron-3_5-Lightning"])
    assert chosen["fast"] == "nvidia/Nemotron-3_5-Lightning"
