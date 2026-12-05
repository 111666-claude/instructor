# Provider Capabilities and Safe Schema Downgrade

The same Pydantic model can be sent to a provider in three different ways:

1. **Strict JSON Schema / structured outputs** — the provider enforces the whole
   schema (`response_format.json_schema` with `strict=True`, or strict tool
   parameters). This usually requires every field to be in `required` and
   `additionalProperties: false`.
2. **Tool / function calling** — the schema lives at
   `tools[0].function.parameters` (or `tools[0].input_schema` for Anthropic,
   `tools[0].function_declarations[0].parameters` for Gemini), and the answer
   comes back as a tool-call arguments JSON string.
3. **Plain JSON mode / prompt-embedded schema** — the schema is text in the
   messages and the answer is ordinary message content.

Providers and gateways differ in which JSON Schema constructs they accept
(nullable encodings, `$ref`/`$defs`, `additionalProperties`, field aliases,
nested lists). `instructor.capabilities` makes those differences explicit and
gives you a small, testable way to build the minimal compatible request and to
degrade **once**, only when a provider explicitly rejects the schema dialect.

The normal `instructor.from_openai(...)`, `from_anthropic(...)`,
`from_genai(...)` and `response_model` flows are unchanged. This module is the
opt-in compatibility layer for cross-provider routing and custom senders.

## Probe capabilities

Every supported family has a static, frozen profile describing its features:

```python
from instructor.capabilities import get_capability_profile, SchemaFeature

profile = get_capability_profile("openai")
assert profile.supports(SchemaFeature.STRICT_JSON_SCHEMA)

anthropic = get_capability_profile("anthropic")
assert anthropic.system_field == "system"  # Anthropic takes a top-level system field

gemini = get_capability_profile("gemini")
assert gemini.supports(SchemaFeature.NULLABLE_KEYWORD)
```

Names accept provider names, `instructor.Provider` enums, `instructor.Mode`
enums and `"provider/model"` strings (`"google"` resolves to the GenAI profile,
`"gemini"` to the legacy Generative AI profile). Unknown providers get the
conservative prompt-JSON profile.

`CapabilityProbe` resolves a `CapabilityReport`. Pass a `live_sender` to observe
one tiny probe request; the probe never retries or downgrades:

```python
import instructor
from instructor.capabilities import CapabilityProbe

report = CapabilityProbe().probe("openai", mode=instructor.Mode.JSON_SCHEMA)
print(report.tier_chain)          # concrete tiers for the route
print(report.dialect_features)   # sorted feature flags
```

## Build a minimal compatible request

`build_compatible_request` returns a `CompatibleRequest` with the ready-to-send
`payload`, the `schema_path` where the schema lives (useful when comparing
routes after a downgrade), the adapted `schema`, the transforms applied, and a
`SchemaSemantics` report of nullable paths, alias wire fields,
`additionalProperties` policies and nested-list paths.

```python
from pydantic import BaseModel, Field
from typing import Optional
from instructor.capabilities import build_compatible_request, RequestTier

class Order(BaseModel):
    order_id: str = Field(alias="orderId")
    note: Optional[str] = None

request = build_compatible_request(
    Order,
    RequestTier.STRICT_JSON_SCHEMA,
    provider="openai",
    messages=[{"role": "user", "content": "Extract the order"}],
    model_name="gpt-4o",
)

# request.payload is a normal chat.completions.create(...) kwargs dict.
# request.schema_path == "response_format.json_schema.schema"
```

Adaptation always copies the cached Pydantic schema, so your model's schema and
the shared generator caches are never mutated. Semantics are preserved:

- `Optional[T]` stays nullable for OpenAI/Anthropic (`anyOf` with `null`),
  becomes `type: ["T", "null"]` for the type-array style, and becomes
  `{..., "nullable": true}` with inlined `$ref`s for Gemini/GenAI.
- A model with `model_config = ConfigDict(extra="allow")` keeps
  `additionalProperties: true` on non-strict tiers; `dict[str, int]` keeps
  `additionalProperties: {type: "integer"}`. Strict tiers necessarily set
  `additionalProperties: false`, and the narrowing is recorded in the report.
- Aliases remain the wire keys (for example `orderId`), and responses validate
  back into the Python field names.

`build_compat_plan` pairs the primary request with exactly one planned fallback
for the provider ladder (for example strict JSON Schema → tools → JSON prompt).

## Run with one safe downgrade

`CapabilityRunner` executes a plan through any sender callable
`sender(request) -> response` (sync) or `async def sender(request)` (async).
The first request uses the plan's primary tier. If the provider raises an
exception that is **classified as an explicit schema incompatibility**
(HTTP 400/422 with schema/tool/`parameters`/`strict`/`$ref` signals, or the
equivalent SDK error), the runner sends the single fallback request and stops.

Authentication (`401`/`403`, `AuthenticationError`), rate limits (`429`,
`RateLimitError`), timeouts, network and 5xx errors are never treated as schema
incompatibility: they fail the run immediately with one attempt.

```python
import instructor
from instructor.capabilities import CapabilityRunner, run_compatible

def sender(request):
    # For a real OpenAI SDK client:
    #   return client.chat.completions.create(**request.payload)
    return my_gateway_call(**request.payload)

runner = CapabilityRunner()
outcome = runner.run(
    Order,
    [{"role": "user", "content": "Extract the order"}],
    sender,
    provider="openai",
    mode=instructor.Mode.TOOLS,
)

if outcome.ok:
    order: Order = outcome.value
    print(outcome.degraded)        # True if the one fallback was used
    print(len(outcome.attempts))   # 1 or 2, never more
else:
    print(outcome.status, outcome.classification.kind)
    raise outcome.error
release = runner.close()           # Confirmable resource release
assert release.released
```

For asynchronous code use `AsyncCapabilityRunner` with `await runner.run(...)`
or the `await arun_compatible(...)` helper. Genuine `asyncio` task cancellation
is propagated after the cancelled outcome is emitted; a `CancelledError` raised
by the sender itself is delivered as a `CANCELLED` outcome.

## Observability and cleanup

Each run streams `CompatEvent` records (`plan_built`, `attempt_started`,
`attempt_succeeded`, `attempt_failed`, `degradation_scheduled`,
`outcome_success`, `outcome_failure`, `outcome_cancelled`, `released`) to
listeners:

```python
events = []
runner = CapabilityRunner(listeners=[lambda event: events.append(event.type)])
```

The returned `CompatOutcome` carries the terminal `status`
(`success`/`failed`/`cancelled`), the parsed `value`, the raw `response`, every
`AttemptRecord` (tier, classification, error, elapsed time), the
`degradation_classification` and the plan. Use `outcome.unwrap()` to get the
value or re-raise the terminal error.

The runner owns only its per-instance listener bus. It registers no global
registry entries, creates no threads or asyncio tasks, and its schema cache is
the bounded `lru_cache` already used by the schema generators. `close()` /
`aclose()` clear the listeners and return a `ReleaseResult` with
`released`/`already_released`/`detail`; closing is idempotent and reusing a
closed runner raises `RuntimeError`. Repeated runs on one runner do not
accumulate listeners or state.

## End-to-end with the real OpenAI SDK

Because a `CompatibleRequest.payload` is ordinary Chat Completions kwargs, the
same runner works against the installed SDK and a loopback or real endpoint:

```python
import instructor
import openai
from instructor.capabilities import CapabilityRunner

client = openai.OpenAI(api_key="...")

def sender(request):
    return client.chat.completions.create(**request.payload)

runner = CapabilityRunner()
outcome = runner.run(
    Order,
    [{"role": "user", "content": "Extract the order"}],
    sender,
    provider="openai",
    mode=instructor.Mode.JSON_SCHEMA,
    model_name="gpt-4o",
)
```

The offline test suite `tests/core/test_capabilities.py` covers the matrix,
schema semantics, classification (including real SDK errors over a loopback
HTTP server), the one-downgrade state machine, cancellation, listener isolation
and release hygiene with fake senders.
