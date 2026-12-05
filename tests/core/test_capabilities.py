"""Tests for provider capability probing and minimal compatible requests.

These tests are fully offline: fake senders drive the runner state machine,
and one loopback HTTP test exercises the real OpenAI SDK exception path.
No API keys or external services are used.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

import instructor
from instructor.capabilities import (
    AsyncCapabilityRunner,
    CapabilityProbe,
    CapabilityRunner,
    CompatEventType,
    CompatLevel,
    CompatOutcome,
    CompatibleRequest,
    OutcomeStatus,
    RejectionKind,
    RequestTier,
    SchemaCompatibilityError,
    SchemaDialect,
    SchemaFeature,
    SchemaTransformRules,
    NullableStyle,
    adapt_schema,
    arun_compatible,
    build_compat_plan,
    build_compatible_request,
    classify_rejection,
    extract_json_text,
    get_capability_profile,
    minimal_compatible_schema,
    probe_capabilities,
    run_compatible,
)
from instructor.mode import Mode
from instructor.utils.providers import Provider


# ---------------------------------------------------------------------------
# Fixture models exercising nullable / alias / additionalProperties / lists
# ---------------------------------------------------------------------------


class Inner(BaseModel):
    """Nested object."""

    sku: str
    quantity: int = Field(default=1)
    note: str | None = None


class RichModel(BaseModel):
    """Model with aliases, nullables, nested lists and free-form maps."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    user_name: str = Field(alias="userName")
    age: int | None = Field(default=None)
    tags: list[str] = Field(default_factory=list)
    items: list[Inner] = Field(default_factory=list)
    metadata_map: dict[str, int] = Field(default_factory=dict)
    maybe_inner: Inner | None = None


class Answer(BaseModel):
    value: int


class FakeSchemaRejection(Exception):
    """Duck-typed provider 400 whose message points at the schema dialect."""

    status_code = 400

    def __init__(
        self, message: str = "Invalid schema for tools[0].function.parameters"
    ) -> None:
        super().__init__(message)


class FakeAuthError(Exception):
    status_code = 401

    def __init__(self) -> None:
        super().__init__("Incorrect API key provided")


class FakeRateLimitError(Exception):
    status_code = 429

    def __init__(self) -> None:
        super().__init__("Rate limit reached for requests")


class FakeBadRequestOther(Exception):
    status_code = 400

    def __init__(self) -> None:
        super().__init__("Missing required parameter: model")


# ---------------------------------------------------------------------------
# Public import surface / compatibility
# ---------------------------------------------------------------------------


def test_module_and_package_import_surface() -> None:
    import instructor.compat as compat

    assert instructor.CapabilityRunner is CapabilityRunner
    assert instructor.AsyncCapabilityRunner is AsyncCapabilityRunner
    assert instructor.probe_capabilities is probe_capabilities
    assert compat.CapabilityRunner is CapabilityRunner
    assert compat.build_compatible_request is build_compatible_request
    # The standalone module works without importing the package lazy machinery.
    import instructor.capabilities as caps

    assert caps.CapabilityFallbackRunner is CapabilityRunner
    assert (
        caps.ProviderCapabilities is get_capability_profile("openai").__class__
    )  # alias is the profile class


def test_existing_schema_generation_still_works() -> None:
    # The new layer must not change the established schema helpers.
    from instructor.processing.schema import generate_openai_schema

    schema = generate_openai_schema(Answer)
    assert schema["name"] == "Answer"
    assert schema["parameters"]["required"] == ["value"]


# ---------------------------------------------------------------------------
# Capability profiles and probing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "provider,expected_family,expected_tier",
    [
        ("openai", "openai", RequestTier.STRICT_JSON_SCHEMA),
        (Provider.OPENAI, "openai", RequestTier.STRICT_JSON_SCHEMA),
        ("openai/gpt-4o", "openai", RequestTier.STRICT_JSON_SCHEMA),
        ("azure", "openai", RequestTier.STRICT_JSON_SCHEMA),
        ("anthropic", "anthropic", RequestTier.TOOLS),
        (Provider.ANTHROPIC, "anthropic", RequestTier.TOOLS),
        ("claude", "anthropic", RequestTier.TOOLS),
        ("gemini", "gemini", RequestTier.GEMINI_TOOLS),
        (Provider.GEMINI, "gemini", RequestTier.GEMINI_TOOLS),
        ("google", "genai", RequestTier.GENAI_TOOLS),
        (Provider.GOOGLE, "genai", RequestTier.GENAI_TOOLS),
        ("genai", "genai", RequestTier.GENAI_TOOLS),
        (Provider.GENAI, "genai", RequestTier.GENAI_TOOLS),
        ("groq", "openai_compat", RequestTier.STRICT_TOOLS),
        ("fireworks", "openai_compat", RequestTier.STRICT_TOOLS),
        ("cerebras", "openai_compat", RequestTier.STRICT_TOOLS),
        ("mistral", "openai_compat", RequestTier.STRICT_TOOLS),
        ("totally-unknown-gateway", "generic", RequestTier.JSON_PROMPT),
    ],
)
def test_profile_resolution(
    provider: Any, expected_family: str, expected_tier: RequestTier
) -> None:
    profile = get_capability_profile(provider)
    assert profile.family == expected_family
    assert profile.level_tiers[CompatLevel.STRICT] is expected_tier or (
        expected_family == "anthropic"
        and profile.level_tiers[CompatLevel.STRICT] is RequestTier.TOOLS
    )


def test_profiles_advertise_key_features() -> None:
    openai = get_capability_profile("openai")
    assert openai.supports(SchemaFeature.STRICT_JSON_SCHEMA)
    assert openai.supports(SchemaFeature.STRICT_TOOLS)
    assert openai.supports(SchemaFeature.JSON_OBJECT)
    assert openai.supports(SchemaFeature.ADDITIONAL_PROPERTIES_FALSE)
    assert openai.supports(SchemaFeature.ALIAS_WIRE_KEYS)

    anthropic = get_capability_profile("anthropic")
    assert anthropic.supports(SchemaFeature.TOOL_CALLS)
    assert not anthropic.supports(SchemaFeature.STRICT_JSON_SCHEMA)
    assert anthropic.system_field == "system"

    gemini = get_capability_profile("gemini")
    assert gemini.supports(SchemaFeature.NULLABLE_KEYWORD)
    assert not gemini.supports(SchemaFeature.REF_DEFS)

    genai = get_capability_profile("genai")
    assert genai.supports(SchemaFeature.JSON_SCHEMA_FORMAT)


def test_profile_matrix_is_immutable() -> None:
    from instructor.capabilities import PROVIDER_CAPABILITY_PROFILES

    with pytest.raises(TypeError):
        PROVIDER_CAPABILITY_PROFILES["new"] = get_capability_profile("openai")  # type: ignore[index]


def test_static_probe_report() -> None:
    report = probe_capabilities("openai", Mode.JSON_SCHEMA)
    assert report.source == "static"
    assert report.provider == "openai"
    assert report.mode == Mode.JSON_SCHEMA.value
    assert SchemaFeature.STRICT_JSON_SCHEMA.value in report.dialect_features
    assert report.tier_chain
    # A fresh probe instance does not retain state on the module.
    assert CapabilityProbe().probe("anthropic").profile.provider == "anthropic"


def test_live_probe_observed_outcomes() -> None:
    accepted = CapabilityProbe().probe(
        "openai", live_sender=lambda _request: {"ok": True}
    )
    assert accepted.source == "live"
    assert accepted.observed == ("primary_accepted",)
    assert accepted.probe_error is None

    def rejecting_sender(_request: CompatibleRequest) -> Any:
        raise FakeSchemaRejection()

    rejected = CapabilityProbe().probe("openai", live_sender=rejecting_sender)
    assert rejected.source == "live"
    assert rejected.observed == ("rejected:schema_incompatible",)
    assert rejected.probe_error and "FakeSchemaRejection" in rejected.probe_error

    def auth_sender(_request: CompatibleRequest) -> Any:
        raise FakeAuthError()

    auth_report = CapabilityProbe().probe("anthropic", live_sender=auth_sender)
    assert auth_report.observed == ("rejected:authentication",)


def test_probe_close_releases_cache_result() -> None:
    probe = CapabilityProbe()
    probe.probe("openai")
    result = probe.close()
    assert result.released is True
    assert result.resource == "capability-probe"
    assert probe.close().already_released is True


# ---------------------------------------------------------------------------
# Schema adaptation semantics preservation
# ---------------------------------------------------------------------------


def test_semantics_report_captures_nullable_alias_extra_and_lists() -> None:
    adapted = adapt_schema(RichModel.model_json_schema(), model=RichModel)
    sem = adapted.semantics
    assert sem is not None
    # Alias wire key -> python field.
    assert sem.alias_wire_fields.get("userName") == "user_name"
    # Nullable paths cover top-level Optional and nested Optional.
    assert "/properties/age" in sem.nullable_paths
    assert "/properties/maybe_inner" in sem.nullable_paths
    assert "/$defs/Inner/properties/note" in sem.nullable_paths or any(
        "note" in path for path in sem.nullable_paths
    )
    # Free-form map keeps its additionalProperties schema policy.
    assert sem.additional_properties["/properties/metadata_map"].startswith("schema:")
    # List of objects is recorded as a nested-list path.
    assert "/properties/items" in sem.nested_list_paths


def test_adapt_does_not_mutate_cached_or_input_schema() -> None:
    from instructor.v2.providers.openai.schema import generate_openai_schema

    cached = generate_openai_schema(RichModel)
    parameters = cached["parameters"]
    before = json.dumps(parameters, sort_keys=True)
    request = build_compatible_request(RichModel, RequestTier.TOOLS, provider="openai")
    # Mutating the emitted request schema must not touch the cached generator.
    request.schema["mutated"] = True
    request.payload["tools"][0]["function"]["parameters"]["mutated"] = True
    after = json.dumps(parameters, sort_keys=True)
    assert before == after
    # A second build is unaffected by the caller's mutation.
    again = build_compatible_request(RichModel, RequestTier.TOOLS, provider="openai")
    assert "mutated" not in again.schema


def test_gemini_dialect_inlines_refs_and_uses_nullable_keyword() -> None:
    adapted = minimal_compatible_schema(RichModel, SchemaDialect.GEMINI_TOOLS)
    blob = json.dumps(adapted.schema, ensure_ascii=False)
    assert "$defs" not in adapted.schema
    assert "$ref" not in blob
    # Optional scalars become nullable: true instead of anyOf null unions.
    assert adapted.schema["properties"]["age"].get("nullable") is True
    # The nested list item was inlined into a full object schema.
    items_node = adapted.schema["properties"]["items"]["items"]
    assert items_node["type"] == "object"
    assert "sku" in items_node["properties"]
    assert "nullable_keyword" in adapted.transforms
    assert "inline_local_refs" in adapted.transforms


def test_type_array_nullable_style() -> None:
    schema = RichModel.model_json_schema()
    adapted = adapt_schema(
        schema, SchemaTransformRules(nullable=NullableStyle.TYPE_ARRAY)
    )
    age = adapted.schema["properties"]["age"]
    assert isinstance(age.get("type"), list) and "null" in age["type"]


def test_strict_dialect_forces_object_rules_and_reports_narrowing() -> None:
    request = build_compatible_request(
        Answer, RequestTier.STRICT_JSON_SCHEMA, provider="openai"
    )
    assert request.schema["additionalProperties"] is False
    assert request.schema["required"] == ["value"]
    assert request.payload["response_format"]["json_schema"]["strict"] is True
    assert request.schema_path == "response_format.json_schema.schema"

    strict_tools = build_compatible_request(
        Answer, RequestTier.STRICT_TOOLS, provider="openai"
    )
    function = strict_tools.payload["tools"][0]["function"]
    assert function["strict"] is True
    assert function["parameters"]["additionalProperties"] is False
    assert strict_tools.schema_path == "tools[0].function.parameters"


def test_strict_build_raises_for_arbitrary_mapping_model() -> None:
    class MapOnly(BaseModel):
        data: dict[str, int]

    with pytest.raises(SchemaCompatibilityError) as exc_info:
        build_compatible_request(
            MapOnly, RequestTier.STRICT_JSON_SCHEMA, provider="openai"
        )
    assert exc_info.value.reason == "strict_unsupported_schema"

    # A plan statically selects a buildable tier instead of crashing.
    plan = build_compat_plan(MapOnly, provider="openai")
    assert plan.primary.tier in {RequestTier.TOOLS, RequestTier.JSON_PROMPT}
    assert plan.fallback is not None


def test_non_strict_degraded_request_preserves_additional_properties() -> None:
    plan = build_compat_plan(RichModel, provider="openai", mode=Mode.JSON_SCHEMA)
    # Primary strict is impossible due to the map field -> plan steps down to
    # tools, whose raw schema retains the map's additionalProperties policy.
    assert plan.primary.tier is RequestTier.TOOLS
    map_policy = plan.primary.semantics.additional_properties[
        "/properties/metadata_map"
    ]
    assert map_policy.startswith("schema:")
    # The actual embedded schema keeps the policy too.
    embedded_map = plan.primary.schema["properties"]["metadata_map"]
    assert isinstance(embedded_map.get("additionalProperties"), dict)


# ---------------------------------------------------------------------------
# Provider-specific request shapes and mode mapping
# ---------------------------------------------------------------------------


def test_openai_tool_request_matches_established_schema() -> None:
    from instructor.processing.schema import generate_openai_schema

    request = build_compatible_request(Answer, RequestTier.TOOLS, provider="openai")
    expected = generate_openai_schema(Answer)
    function = request.payload["tools"][0]["function"]
    assert function["name"] == expected["name"]
    assert function["parameters"] == expected["parameters"]
    assert request.payload["tool_choice"]["function"]["name"] == "Answer"
    assert request.extraction.location == "tool_call_arguments"


def test_openai_json_prompt_request_embeds_schema_and_json_object() -> None:
    request = build_compatible_request(
        Answer,
        RequestTier.JSON_PROMPT,
        provider="openai",
        messages=[{"role": "user", "content": "extract"}],
    )
    assert request.payload["response_format"] == {"type": "json_object"}
    system_message = request.payload["messages"][0]
    assert system_message["role"] == "system"
    assert "JSON Schema" in system_message["content"]
    assert '"value"' in system_message["content"]
    assert request.extraction.location == "message_content_json"


def test_anthropic_tool_and_json_shapes() -> None:
    tool = build_compatible_request(
        Answer,
        RequestTier.TOOLS,
        provider="anthropic",
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "sys"},
        ],
    )
    assert tool.payload["tools"][0]["input_schema"]["type"] == "object"
    assert tool.payload["tool_choice"]["type"] == "tool"
    # System messages are lifted to the top-level ``system`` field.
    assert "sys" in tool.payload["system"]
    assert all(m["role"] != "system" for m in tool.payload["messages"])
    assert tool.schema_path == "tools[0].input_schema"
    assert tool.extraction.flavor == "anthropic"

    prompt = build_compatible_request(
        Answer, RequestTier.JSON_PROMPT, provider="anthropic"
    )
    assert "system" in prompt.payload
    assert "JSON Schema" in prompt.payload["system"]
    assert "response_format" not in prompt.payload


def test_gemini_and_genai_shapes() -> None:
    gemini = build_compatible_request(
        RichModel, RequestTier.GEMINI_TOOLS, provider="gemini"
    )
    declaration = gemini.payload["tools"][0]["function_declarations"][0]
    assert declaration["name"] == "RichModel"
    assert declaration["parameters"]["properties"]["age"].get("nullable") is True
    assert gemini.extraction.flavor == "gemini"

    genai_tools = build_compatible_request(
        RichModel, RequestTier.GENAI_TOOLS, provider="genai"
    )
    assert genai_tools.payload["config"]["tools"][0]["function_declarations"]
    assert genai_tools.extraction.flavor == "genai"

    genai_json = build_compatible_request(
        Answer, RequestTier.GENAI_JSON, provider="genai"
    )
    assert genai_json.payload["config"]["response_mime_type"] == "application/json"
    assert genai_json.payload["config"]["response_schema"]["properties"]["value"]


@pytest.mark.parametrize(
    "mode,provider,tier",
    [
        (Mode.JSON_SCHEMA, "openai", RequestTier.STRICT_JSON_SCHEMA),
        (Mode.TOOLS, "openai", RequestTier.TOOLS),
        (Mode.TOOLS, "openai", RequestTier.STRICT_TOOLS),  # strict=True below
        (Mode.ANTHROPIC_TOOLS, "anthropic", RequestTier.TOOLS),
        (Mode.ANTHROPIC_JSON, "anthropic", RequestTier.JSON_PROMPT),
        (Mode.GEMINI_TOOLS, "gemini", RequestTier.GEMINI_TOOLS),
        (Mode.GENAI_JSON, "genai", RequestTier.GENAI_JSON),
        (Mode.GENAI_TOOLS, "genai", RequestTier.GENAI_TOOLS),
    ],
)
def test_mode_enum_maps_to_tier(mode: Mode, provider: str, tier: RequestTier) -> None:
    strict = True if tier is RequestTier.STRICT_TOOLS else None
    request = build_compatible_request(
        Answer, provider=provider, mode=mode, strict=strict
    )
    assert request.tier is tier


def test_plan_contains_primary_and_single_fallback() -> None:
    plan = build_compat_plan(
        Answer,
        provider="openai",
        mode=Mode.JSON_SCHEMA,
        messages=[{"role": "user", "content": "x"}],
        model_name="gpt-test",
    )
    assert plan.max_degradations == 1
    assert plan.primary.tier is RequestTier.STRICT_JSON_SCHEMA
    assert plan.fallback is not None
    assert plan.fallback.tier is RequestTier.TOOLS
    assert plan.primary.payload["model"] == "gpt-test"
    # The JSON tier has no further fallback.
    json_plan = build_compat_plan(Answer, provider="openai", tier=CompatLevel.JSON)
    assert json_plan.fallback is None


# ---------------------------------------------------------------------------
# Rejection classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc,kind,eligible",
    [
        (FakeSchemaRejection(), RejectionKind.SCHEMA_INCOMPATIBLE, True),
        (
            FakeSchemaRejection(
                "Invalid value at 'tools.function_declarations[0].parameters'"
            ),
            RejectionKind.SCHEMA_INCOMPATIBLE,
            True,
        ),
        (
            FakeSchemaRejection(
                "response_format json_schema is not supported by this model"
            ),
            RejectionKind.SCHEMA_INCOMPATIBLE,
            True,
        ),
        (FakeAuthError(), RejectionKind.AUTHENTICATION, False),
        (FakeRateLimitError(), RejectionKind.RATE_LIMIT, False),
        (FakeBadRequestOther(), RejectionKind.REQUEST_INVALID, False),
        (TimeoutError("read timed out"), RejectionKind.TIMEOUT, False),
        (ConnectionError("connection reset"), RejectionKind.NETWORK, False),
        (asyncio.CancelledError(), RejectionKind.CANCELLED, False),
    ],
)
def test_classify_rejection(
    exc: Exception, kind: RejectionKind, eligible: bool
) -> None:
    classification = classify_rejection(exc)
    assert classification.kind is kind
    assert classification.degradation_eligible is eligible
    assert not (
        kind in {RejectionKind.AUTHENTICATION, RejectionKind.RATE_LIMIT} and eligible
    )


def test_classifier_unwraps_instructor_retry_exception() -> None:
    from instructor.v2.core.errors import InstructorRetryException

    cause = FakeSchemaRejection(
        "Invalid schema for response_format.json_schema: strict requires "
        "all fields in required"
    )
    wrapped = InstructorRetryException(
        "provider call failed", n_attempts=1, total_usage=None
    )
    wrapped.__cause__ = cause
    classification = classify_rejection(wrapped)
    assert classification.kind is RejectionKind.SCHEMA_INCOMPATIBLE
    assert classification.degradation_eligible is True


def test_auth_and_rate_messages_beat_schema_keywords() -> None:
    # A 401 whose text mentions schema must still be an auth failure.
    class WeirdAuth(Exception):
        status_code = 401

        def __init__(self) -> None:
            super().__init__("Authentication failed for schema endpoint")

    assert classify_rejection(WeirdAuth()).kind is RejectionKind.AUTHENTICATION

    class WeirdRate(Exception):
        status_code = 429

        def __init__(self) -> None:
            super().__init__("Rate limit for json_schema requests exceeded")

    assert classify_rejection(WeirdRate()).kind is RejectionKind.RATE_LIMIT


# ---------------------------------------------------------------------------
# Runner state machine (sync)
# ---------------------------------------------------------------------------


class RecordingSender:
    def __init__(self, behavior: list[Any]) -> None:
        self.behavior = list(behavior)
        self.requests: list[CompatibleRequest] = []

    def __call__(self, request: CompatibleRequest) -> Any:
        self.requests.append(request)
        item = self.behavior[min(len(self.requests) - 1, len(self.behavior) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item


def _tool_response(
    model: type[BaseModel], payload: dict[str, Any] | str
) -> dict[str, Any]:
    arguments = payload if isinstance(payload, str) else json.dumps(payload)
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": model.__name__,
                                "arguments": arguments,
                            },
                        }
                    ],
                }
            }
        ]
    }


def test_runner_success_uses_primary_once_and_emits_events() -> None:
    sender = RecordingSender([_tool_response(Answer, {"value": 7})])
    events: list[CompatEventType] = []
    runner = CapabilityRunner(listeners=[lambda e: events.append(e.type)])
    outcome = runner.run(
        Answer,
        [{"role": "user", "content": "extract"}],
        sender,
        provider="openai",
        mode=Mode.TOOLS,
    )
    assert isinstance(outcome, CompatOutcome)
    assert outcome.status is OutcomeStatus.SUCCESS
    assert outcome.ok and outcome.value is not None and outcome.value.value == 7
    assert len(sender.requests) == 1
    assert not outcome.degraded
    assert [a.index for a in outcome.attempts] == [0]
    assert CompatEventType.ATTEMPT_STARTED in events
    assert CompatEventType.ATTEMPT_SUCCEEDED in events
    assert CompatEventType.OUTCOME_SUCCESS in events
    assert runner.last_outcome is outcome
    runner.close()


def test_runner_degrades_exactly_once_on_schema_rejection() -> None:
    good = {"choices": [{"message": {"role": "assistant", "content": '{"value": 42}'}}]}
    sender = RecordingSender([FakeSchemaRejection(), good])
    events: list[Any] = []
    runner = CapabilityRunner(listeners=[lambda e: events.append(e)])
    outcome = runner.run(
        Answer,
        [{"role": "user", "content": "extract"}],
        sender,
        provider="openai",
        mode=Mode.JSON_SCHEMA,
    )
    assert outcome.status is OutcomeStatus.SUCCESS
    assert outcome.degraded is True
    assert outcome.value.value == 42
    # Exactly two sender calls: primary + the single planned fallback.
    assert len(sender.requests) == 2
    assert sender.requests[0].tier is RequestTier.STRICT_JSON_SCHEMA
    assert sender.requests[1].tier is RequestTier.TOOLS
    kinds = [e.type for e in events]
    assert CompatEventType.DEGRADATION_SCHEDULED in kinds
    degrade_event = next(
        e for e in events if e.type is CompatEventType.DEGRADATION_SCHEDULED
    )
    assert degrade_event.data["fallback_tier"] == RequestTier.TOOLS.value
    assert outcome.degradation_classification is not None
    assert outcome.degradation_classification.kind is RejectionKind.SCHEMA_INCOMPATIBLE
    assert outcome.attempts[0].classification.kind is RejectionKind.SCHEMA_INCOMPATIBLE
    assert outcome.attempts[1].status == "succeeded"
    runner.close()


def test_runner_never_degrades_twice_when_fallback_also_rejected() -> None:
    sender = RecordingSender(
        [
            FakeSchemaRejection(
                "first rejection: invalid tools[0].function.parameters schema"
            ),
            FakeSchemaRejection(
                "second rejection: json_schema dialect still unsupported"
            ),
        ]
    )
    runner = CapabilityRunner()
    outcome = runner.run(
        Answer,
        [{"role": "user", "content": "x"}],
        sender,
        provider="openai",
        mode=Mode.JSON_SCHEMA,
    )
    assert outcome.status is OutcomeStatus.FAILED
    assert outcome.degraded is True
    # Hard guarantee: at most two HTTP/sender attempts.
    assert len(sender.requests) == 2
    assert len(outcome.attempts) == 2
    assert outcome.classification.kind is RejectionKind.SCHEMA_INCOMPATIBLE
    assert isinstance(outcome.error, FakeSchemaRejection)
    with pytest.raises(FakeSchemaRejection):
        outcome.unwrap()
    runner.close()


@pytest.mark.parametrize(
    "exc,kind",
    [
        (FakeAuthError(), RejectionKind.AUTHENTICATION),
        (FakeRateLimitError(), RejectionKind.RATE_LIMIT),
        (FakeBadRequestOther(), RejectionKind.REQUEST_INVALID),
        (ConnectionError("boom"), RejectionKind.NETWORK),
    ],
)
def test_runner_does_not_degrade_for_non_schema_rejections(
    exc: Exception, kind: RejectionKind
) -> None:
    sender = RecordingSender([exc, _tool_response(Answer, {"value": 1})])
    runner = CapabilityRunner()
    outcome = runner.run(
        Answer,
        [{"role": "user", "content": "x"}],
        sender,
        provider="openai",
        mode=Mode.JSON_SCHEMA,
    )
    assert outcome.status is OutcomeStatus.FAILED
    assert outcome.degraded is False
    assert len(sender.requests) == 1  # fallback never sent
    assert outcome.classification.kind is kind
    runner.close()


def test_runner_parse_failure_is_not_a_schema_rejection() -> None:
    bad_response = {"choices": [{"message": {"content": "not json at all"}}]}
    sender = RecordingSender([bad_response])
    runner = CapabilityRunner()
    outcome = runner.run(
        Answer, [{"role": "user", "content": "x"}], sender, provider="openai"
    )
    assert outcome.status is OutcomeStatus.FAILED
    assert len(sender.requests) == 1
    assert outcome.attempts[0].status == "parse_failed"
    runner.close()


def test_listener_exception_is_isolated() -> None:
    def bad_listener(_event: Any) -> None:
        raise RuntimeError("listener boom")

    sender = RecordingSender([_tool_response(Answer, {"value": 1})])
    runner = CapabilityRunner(listeners=[bad_listener])
    outcome = runner.run(Answer, [{"role": "user", "content": "x"}], sender)
    assert outcome.status is OutcomeStatus.SUCCESS
    runner.close()


def test_sync_runner_reports_cancelled_outcome() -> None:
    def raising_sender(_request: CompatibleRequest) -> Any:
        raise asyncio.CancelledError()

    runner = CapabilityRunner()
    outcome = runner.run(Answer, [{"role": "user", "content": "x"}], raising_sender)
    assert outcome.status is OutcomeStatus.CANCELLED
    assert outcome.cancelled
    runner.close()


def test_functional_run_compatible_releases_runner() -> None:
    sender = RecordingSender([_tool_response(Answer, {"value": 9})])
    events: list[CompatEventType] = []
    outcome = run_compatible(
        Answer,
        [{"role": "user", "content": "x"}],
        sender,
        listeners=[lambda e: events.append(e.type)],
    )
    assert outcome.status is OutcomeStatus.SUCCESS
    assert outcome.value.value == 9
    assert CompatEventType.OUTCOME_SUCCESS in events


# ---------------------------------------------------------------------------
# Runner hygiene: no accumulation, confirmable release, idempotent close
# ---------------------------------------------------------------------------


def test_repeated_runs_do_not_accumulate_listeners_or_state() -> None:
    listener_calls = 0

    def listener(_event: Any) -> None:
        nonlocal listener_calls
        listener_calls += 1

    runner = CapabilityRunner(listeners=[listener])
    assert len(runner.listeners) == 1
    profile_count = len(instructor.capabilities.PROVIDER_CAPABILITY_PROFILES)
    threads_before = threading.active_count()

    for i in range(12):
        sender = RecordingSender([_tool_response(Answer, {"value": i})])
        outcome = runner.run(Answer, [{"role": "user", "content": "x"}], sender)
        assert outcome.ok
        assert len(runner.listeners) == 1  # runs never subscribe themselves
        assert runner.run_count == i + 1

    assert len(runner.listeners) == 1
    assert len(instructor.capabilities.PROVIDER_CAPABILITY_PROFILES) == profile_count
    assert threading.active_count() <= threads_before + 1  # no runner threads
    assert listener_calls > 0

    result = runner.close()
    assert result.released is True and result.already_released is False
    assert len(runner.listeners) == 0
    again = runner.close()
    assert again.released is False and again.already_released is True

    with pytest.raises(RuntimeError):
        runner.run(Answer, [], RecordingSender([]))
    with pytest.raises(RuntimeError):
        runner.add_listener(lambda _e: None)


def test_event_bus_unsubscribe_and_context_manager() -> None:
    bus = instructor.capabilities.EventBus()
    calls: list[int] = []
    unsubscribe = bus.subscribe(lambda _e: calls.append(1))
    assert len(bus) == 1
    bus.emit(
        instructor.capabilities.CompatEvent(
            type=CompatEventType.ATTEMPT_STARTED, at=0.0, message="x"
        )
    )
    assert calls == [1]
    assert unsubscribe() is None  # unsubscribe closure removes the listener
    assert len(bus) == 0
    bus.clear()

    with CapabilityRunner() as runner:
        assert runner.closed is False
    assert runner.closed is True


# ---------------------------------------------------------------------------
# Async runner parity and cancellation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_runner_degrade_and_parse_alias_nested_model() -> None:
    calls = 0

    async def sender(_request: CompatibleRequest) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            # RichModel contains a free-form map, so the plan's primary is the
            # non-strict tools tier; the gateway still rejects that dialect.
            raise FakeSchemaRejection(
                "schema rejection: this gateway rejects additionalProperties "
                "and $ref in tools[0].function.parameters"
            )
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "userName": "alice",
                                "age": 30,
                                "tags": ["a"],
                                "items": [
                                    {"sku": "S1", "quantity": 2, "note": "fragile"}
                                ],
                                "metadata_map": {"k": 1},
                                "maybe_inner": None,
                                "extra_field": "preserved",
                            }
                        )
                    }
                }
            ]
        }

    runner = AsyncCapabilityRunner()
    outcome = await runner.run(
        RichModel,
        [{"role": "user", "content": "extract"}],
        sender,
        provider="openai",
        mode=Mode.JSON_SCHEMA,
    )
    assert outcome.status is OutcomeStatus.SUCCESS
    assert outcome.degraded is True
    assert calls == 2
    model = outcome.value
    assert isinstance(model, RichModel)
    assert model.user_name == "alice"  # alias wire key validated into python field
    assert model.age == 30
    assert model.items[0].sku == "S1"
    assert model.model_extra and model.model_extra.get("extra_field") == "preserved"
    release = await runner.aclose()
    assert release.released is True
    pending = [
        t
        for t in asyncio.all_tasks()
        if not t.done() and t is not asyncio.current_task()
    ]
    assert pending == []


@pytest.mark.asyncio
async def test_async_rate_limit_single_attempt_and_cancel_observability() -> None:
    async def rate_sender(_request: CompatibleRequest) -> Any:
        raise FakeRateLimitError()

    runner = AsyncCapabilityRunner()
    outcome = await runner.run(Answer, [{"role": "user", "content": "x"}], rate_sender)
    assert outcome.status is OutcomeStatus.FAILED
    assert outcome.classification.kind is RejectionKind.RATE_LIMIT
    assert len(outcome.attempts) == 1
    await runner.aclose()

    events: list[str] = []
    runner2 = AsyncCapabilityRunner(listeners=[lambda e: events.append(e.type.value)])

    async def slow_sender(_request: CompatibleRequest) -> Any:
        await asyncio.sleep(30)

    task = asyncio.create_task(
        runner2.run(Answer, [{"role": "user", "content": "x"}], slow_sender)
    )
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert runner2.last_outcome is not None
    assert runner2.last_outcome.status is OutcomeStatus.CANCELLED
    assert "compat:outcome_cancelled" in events
    await runner2.aclose()


@pytest.mark.asyncio
async def test_async_context_manager_and_functional_helper() -> None:
    async def sender(_request: CompatibleRequest) -> Any:
        return _tool_response(Answer, {"value": 5})

    async with AsyncCapabilityRunner() as runner:
        outcome = await runner.run(Answer, [{"role": "user", "content": "x"}], sender)
        assert outcome.ok
    assert runner.closed is True

    outcome = await arun_compatible(Answer, [{"role": "user", "content": "x"}], sender)
    assert outcome.status is OutcomeStatus.SUCCESS
    assert outcome.value.value == 5


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def test_extract_json_from_provider_shapes() -> None:
    openai_req = build_compatible_request(Answer, RequestTier.TOOLS, provider="openai")
    openai_resp = _tool_response(Answer, {"value": 3})
    assert json.loads(extract_json_text(openai_resp, openai_req) or "") == {"value": 3}

    anthropic_req = build_compatible_request(
        Answer, RequestTier.TOOLS, provider="anthropic"
    )
    anthropic_resp = {
        "content": [
            {"type": "text", "text": "before"},
            {"type": "tool_use", "name": "Answer", "input": {"value": 4}, "id": "t1"},
        ]
    }
    assert json.loads(extract_json_text(anthropic_resp, anthropic_req) or "") == {
        "value": 4
    }

    gemini_req = build_compatible_request(
        Answer, RequestTier.GEMINI_TOOLS, provider="gemini"
    )

    class FunctionCall:
        name = "Answer"

        @staticmethod
        def to_dict() -> dict[str, Any]:
            return {"args": {"value": 6}}

    gemini_resp = {
        "candidates": [{"content": {"parts": [{"function_call": FunctionCall()}]}}]
    }
    assert json.loads(extract_json_text(gemini_resp, gemini_req) or "") == {"value": 6}

    fenced = {"choices": [{"message": {"content": '```json\n{"value": 8}\n```'}}]}
    json_req = build_compatible_request(
        Answer, RequestTier.JSON_PROMPT, provider="openai"
    )
    assert json.loads(extract_json_text(fenced, json_req) or "") == {"value": 8}


# ---------------------------------------------------------------------------
# Real OpenAI SDK against a loopback HTTP server: classification over the wire
# ---------------------------------------------------------------------------


class _LoopbackState:
    def __init__(self, replies: list[tuple[int, dict[str, Any]]]) -> None:
        self.replies = replies
        self.requests: list[dict[str, Any]] = []
        self.entered = threading.Event()


@pytest.fixture
def loopback_openai() -> Any:
    import openai

    state = _LoopbackState([])

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            state.requests.append(body)
            state.entered.set()
            index = min(len(state.requests) - 1, len(state.replies) - 1)
            status, payload = state.replies[index]
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    sdk = openai.OpenAI(api_key="local-only", base_url=base_url, max_retries=0)
    try:
        yield state, sdk
    finally:
        sdk.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _error_payload(
    message: str, error_type: str = "invalid_request_error"
) -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type, "code": "invalid_value"}}


def test_loopback_schema_rejection_triggers_one_safe_degrade(
    loopback_openai: Any,
) -> None:
    state, sdk = loopback_openai
    state.replies = [
        (
            400,
            _error_payload(
                "Invalid schema for response_format 'Answer': strict mode is not supported "
                "by this model (additionalProperties must be false)."
            ),
        ),
        (
            200,
            {
                "id": "chatcmpl-local",
                "object": "chat.completion",
                "created": 0,
                "model": "local",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"value": 7}'},
                    }
                ],
            },
        ),
    ]

    def sender(request: CompatibleRequest) -> Any:
        return sdk.chat.completions.create(**request.payload)

    runner = CapabilityRunner()
    outcome = runner.run(
        Answer,
        [{"role": "user", "content": "extract"}],
        sender,
        provider="openai",
        mode=Mode.JSON_SCHEMA,
        model_name="local",
    )
    assert outcome.status is OutcomeStatus.SUCCESS
    assert outcome.degraded is True
    assert outcome.value.value == 7
    assert len(state.requests) == 2
    # First request used strict json_schema; the retry used tools.
    assert state.requests[0]["response_format"]["json_schema"]["strict"] is True
    assert "tools" in state.requests[1]
    runner.close()


@pytest.mark.parametrize(
    "status,kind",
    [(401, RejectionKind.AUTHENTICATION), (429, RejectionKind.RATE_LIMIT)],
)
def test_loopback_auth_and_rate_are_not_schema_rejections(
    loopback_openai: Any, status: int, kind: RejectionKind
) -> None:
    state, sdk = loopback_openai
    state.replies = [
        (
            status,
            _error_payload(
                "Incorrect API key provided" if status == 401 else "Rate limit reached",
                error_type="authentication_error"
                if status == 401
                else "rate_limit_error",
            ),
        ),
    ]

    def sender(request: CompatibleRequest) -> Any:
        return sdk.chat.completions.create(**request.payload)

    runner = CapabilityRunner()
    outcome = runner.run(
        Answer,
        [{"role": "user", "content": "extract"}],
        sender,
        provider="openai",
        mode=Mode.JSON_SCHEMA,
        model_name="local",
    )
    assert outcome.status is OutcomeStatus.FAILED
    assert outcome.classification.kind is kind
    assert outcome.degraded is False
    assert len(state.requests) == 1
    runner.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
