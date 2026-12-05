"""Provider capability probing and minimal schema-compatible requests.

The same Pydantic response model can be carried to a provider through three
different request families, and each family speaks a slightly different JSON
Schema dialect:

* **strict JSON Schema / structured outputs** (``response_format.json_schema``
  with ``strict=True`` or strict tool parameters) -- the provider enforces the
  whole schema, which usually requires every field to be listed as required,
  ``additionalProperties: false`` and a restricted nullable encoding;
* **tool / function calling** (``tools`` + ``tool_choice``) -- the schema lives
  at ``tools[0].function.parameters`` and the model reply is a tool-call
  arguments JSON string;
* **plain JSON mode / prompt-embedded JSON Schema** -- the schema is text in
  the messages and the reply is ordinary message content.

When a request is rejected because the *schema dialect* is unsupported (for
example a gateway that rejects ``$ref``/``anyOf`` or strict-only keywords),
the field path of the schema and of the extracted payload changes together
with the request family. This module makes that variation explicit and
deterministic:

1. :class:`CapabilityProfile` describes the probeable feature set of a provider
   family; :func:`probe_capabilities` resolves it (static matrix plus optional
   observation of a real probe).
2. :func:`build_compatible_request` generates the smallest request that carries
   the model's semantics to a chosen dialect. The adaptation never mutates the
   cached Pydantic schema and explicitly reports how ``nullable``,
   ``additionalProperties`` and field aliases were preserved.
3. :class:`CapabilityRunner` executes a :class:`CompatPlan`. The primary request
   is sent first; only an *explicit, classified schema-incompatibility
   rejection* triggers the single planned degraded retry. Authentication and
   rate-limit errors (and every other non-schema failure) are never downgraded.
4. Every run produces an observable :class:`CompatOutcome` (success, failure or
   cancellation) and streams :class:`CompatEvent` records to listeners. The
   runner owns no global registry, cache, thread or task, its listener bus is
   per instance, and :meth:`CapabilityRunner.close` returns a confirmable
   :class:`ReleaseResult`.

The module imports only the standard library and Pydantic; optional provider
SDKs are never imported, so the whole surface is unit-testable with fake
senders.
"""

from __future__ import annotations

import asyncio
import enum
import re
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

__all__ = [
    # Capability model
    "SchemaFeature",
    "NullableStyle",
    "SchemaDialect",
    "CompatLevel",
    "RequestTier",
    "CapabilityProfile",
    "CapabilityReport",
    "CapabilityProbe",
    "PROVIDER_CAPABILITY_PROFILES",
    "get_capability_profile",
    "get_capabilities",
    "probe_capabilities",
    # Schema adaptation
    "SchemaSemantics",
    "AdaptedSchema",
    "SchemaTransformRules",
    "adapt_schema",
    "analyze_schema_semantics",
    "minimal_compatible_schema",
    "SchemaCompatibilityError",
    # Rejection classification
    "RejectionKind",
    "RejectionClassification",
    "classify_rejection",
    "is_schema_incompatible_rejection",
    # Requests and plans
    "ExtractionHint",
    "CompatibleRequest",
    "CompatPlan",
    "build_compatible_request",
    "build_compat_plan",
    "build_request_plan",
    "extract_json_text",
    "parse_response_model",
    # Observability
    "CompatEventType",
    "CompatEvent",
    "CompatListener",
    "EventBus",
    "AttemptRecord",
    "OutcomeStatus",
    "CompatOutcome",
    # Execution
    "Sender",
    "AsyncSender",
    "CapabilityRunner",
    "AsyncCapabilityRunner",
    "CompatExecutor",
    "CapabilityFallbackRunner",
    "run_compatible",
    "arun_compatible",
    # Lifecycle
    "ReleaseResult",
]

T = TypeVar("T", bound=BaseModel)

_JSON_POINTER_ESCAPE = re.compile(r"[~/]")


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class SchemaFeature(str, enum.Enum):
    """Fine-grained schema-dialect features a provider may advertise."""

    TOOL_CALLS = "tool_calls"
    STRICT_TOOLS = "strict_tools"
    JSON_SCHEMA_FORMAT = "json_schema_format"
    STRICT_JSON_SCHEMA = "strict_json_schema"
    JSON_OBJECT = "json_object"
    JSON_PROMPT_SCHEMA = "json_prompt_schema"
    NULLABLE_ANY_OF = "nullable_any_of"
    NULLABLE_TYPE_ARRAY = "nullable_type_array"
    NULLABLE_KEYWORD = "nullable_keyword"
    ADDITIONAL_PROPERTIES_FALSE = "additional_properties_false"
    ADDITIONAL_PROPERTIES_SCHEMA = "additional_properties_schema"
    ADDITIONAL_PROPERTIES_ANY = "additional_properties_any"
    ALIAS_WIRE_KEYS = "alias_wire_keys"
    REF_DEFS = "ref_defs"
    NESTED_OBJECTS = "nested_objects"
    NESTED_ARRAYS = "nested_arrays"
    ALL_FIELDS_REQUIRED = "all_fields_required"
    NON_NULL_UNIONS = "non_null_unions"


class NullableStyle(str, enum.Enum):
    """How a dialect expects ``Optional[T]`` / nullable fields encoded."""

    KEEP_ANY_OF = "keep_any_of"
    TYPE_ARRAY = "type_array"
    KEYWORD = "keyword"


class SchemaDialect(str, enum.Enum):
    """Concrete request/schema dialects emitted by the builders."""

    OPENAI_STRICT_JSON_SCHEMA = "openai_strict_json_schema"
    OPENAI_STRICT_TOOLS = "openai_strict_tools"
    OPENAI_TOOLS = "openai_tools"
    OPENAI_JSON_PROMPT = "openai_json_prompt"
    ANTHROPIC_TOOLS = "anthropic_tools"
    ANTHROPIC_JSON_PROMPT = "anthropic_json_prompt"
    GEMINI_TOOLS = "gemini_tools"
    GEMINI_JSON_PROMPT = "gemini_json_prompt"
    GENAI_TOOLS = "genai_tools"
    GENAI_JSON = "genai_json"
    GENERIC_JSON_PROMPT = "generic_json_prompt"


class CompatLevel(str, enum.Enum):
    """The three compatibility levels named in the task contract."""

    STRICT = "strict"
    TOOLS = "tools"
    JSON = "json"

    def downgrade(self) -> CompatLevel | None:
        """Return the single safer level reached after one rejection."""

        return {
            CompatLevel.STRICT: CompatLevel.TOOLS,
            CompatLevel.TOOLS: CompatLevel.JSON,
            CompatLevel.JSON: None,
        }[self]


class RequestTier(str, enum.Enum):
    """Concrete wire tiers. Each tier belongs to one :class:`CompatLevel`."""

    STRICT_JSON_SCHEMA = "strict_json_schema"
    STRICT_TOOLS = "strict_tools"
    TOOLS = "tools"
    GEMINI_TOOLS = "gemini_tools"
    GENAI_TOOLS = "genai_tools"
    JSON_PROMPT = "json_prompt"
    GENAI_JSON = "genai_json"

    @property
    def level(self) -> CompatLevel:
        if self in {RequestTier.STRICT_JSON_SCHEMA, RequestTier.STRICT_TOOLS}:
            return CompatLevel.STRICT
        if self in {
            RequestTier.TOOLS,
            RequestTier.GEMINI_TOOLS,
            RequestTier.GENAI_TOOLS,
        }:
            return CompatLevel.TOOLS
        return CompatLevel.JSON


class RejectionKind(str, enum.Enum):
    """Classification of a provider failure during a compatibility run."""

    SCHEMA_INCOMPATIBLE = "schema_incompatible"
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    SERVER_ERROR = "server_error"
    NETWORK = "network"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    REQUEST_INVALID = "request_invalid"
    UNKNOWN = "unknown"


class OutcomeStatus(str, enum.Enum):
    """Terminal status of a compatibility execution."""

    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CompatEventType(str, enum.Enum):
    """Observable events emitted while planning and executing a plan."""

    PLAN_BUILT = "compat:plan_built"
    ATTEMPT_STARTED = "compat:attempt_started"
    ATTEMPT_SUCCEEDED = "compat:attempt_succeeded"
    ATTEMPT_FAILED = "compat:attempt_failed"
    DEGRADATION_SCHEDULED = "compat:degradation_scheduled"
    OUTCOME_SUCCESS = "compat:outcome_success"
    OUTCOME_FAILURE = "compat:outcome_failure"
    OUTCOME_CANCELLED = "compat:outcome_cancelled"
    RELEASED = "compat:released"


# ---------------------------------------------------------------------------
# Errors and semantic reports
# ---------------------------------------------------------------------------


class SchemaCompatibilityError(Exception):
    """A schema cannot be shaped for the requested dialect.

    This is a *build-time* incompatibility (for example strict mode applied to
    an arbitrary ``dict`` mapping). It is distinct from a provider rejecting a
    sent request at runtime; the runner only downgrades after the latter.
    """

    def __init__(self, message: str, *, reason: str = "unsupported_schema") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class RejectionClassification:
    """Result of classifying a provider/SDK exception."""

    kind: RejectionKind
    degradation_eligible: bool
    status_code: int | None
    provider_code: str | None
    error_type: str
    reason: str

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.kind is RejectionKind.SCHEMA_INCOMPATIBLE


@dataclass(frozen=True)
class SchemaSemantics:
    """The model semantics that adaptation must preserve.

    All paths are JSON pointers into the generated JSON Schema (the same
    document embedded in the request), which lets callers compare where a field
    lives before and after a downgrade.
    """

    nullable_paths: tuple[str, ...] = ()
    alias_wire_fields: Mapping[str, str] = field(default_factory=dict)
    additional_properties: Mapping[str, str] = field(default_factory=dict)
    nested_list_paths: tuple[str, ...] = ()
    ref_count: int = 0
    schema_title: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "nullable_paths": list(self.nullable_paths),
            "alias_wire_fields": dict(self.alias_wire_fields),
            "additional_properties": dict(self.additional_properties),
            "nested_list_paths": list(self.nested_list_paths),
            "ref_count": self.ref_count,
            "schema_title": self.schema_title,
        }


@dataclass
class SchemaTransformRules:
    """Knobs describing how a target dialect wants the raw schema shaped."""

    nullable: NullableStyle = NullableStyle.KEEP_ANY_OF
    inline_refs: bool = False
    strict_object: bool = False
    gemini_keyword_nullable: bool = False
    label: str = "raw"


@dataclass
class AdaptedSchema:
    """A schema plus the record of every transform applied to it."""

    schema: dict[str, Any]
    semantics: SchemaSemantics
    transforms: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Schema copying and analysis
# ---------------------------------------------------------------------------


def _json_pointer(parts: Sequence[str | int]) -> str:
    out: list[str] = []
    for part in parts:
        token = str(part).replace("~", "~0").replace("/", "~1")
        out.append(token)
    return "/" + "/".join(out) if out else ""


def copy_json_schema(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """Copy JSON containers while preserving shared references.

    Scalars are returned as-is. The memo keeps recursive/shared schemas intact
    and avoids quadratic copying for large ``$defs`` graphs.
    """

    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        copied: dict[Any, Any] = {}
        memo[identity] = copied
        for key, item in value.items():
            copied[copy_json_schema(key, memo)] = copy_json_schema(item, memo)
        return copied
    if isinstance(value, list):
        copied_list: list[Any] = []
        memo[identity] = copied_list
        copied_list.extend(copy_json_schema(item, memo) for item in value)
        return copied_list
    # Pydantic schemas are plain JSON, but be safe for exotic metadata.
    import copy

    return copy.deepcopy(value)


@lru_cache(maxsize=256)
def raw_model_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return Pydantic's default (alias-aware) JSON Schema for a model.

    The cache is bounded and keyed by model class, matching the existing
    ``generate_openai_schema`` cache. Callers receive the cached object and
    must copy before adapting.
    """

    return model.model_json_schema()


def _field_alias_map(
    model: type[BaseModel] | None, schema: dict[str, Any]
) -> dict[str, str]:
    if model is None:
        return {}
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return {}
    alias_map: dict[str, str] = {}
    for python_name, field_info in model.model_fields.items():
        wire = field_info.alias or field_info.serialization_alias or python_name
        if wire in properties and wire != python_name:
            alias_map[wire] = python_name
        elif python_name in properties and (
            field_info.alias or field_info.serialization_alias
        ):
            # Schema was generated with a different alias policy; still record it.
            alias_map[
                field_info.alias or field_info.serialization_alias or python_name
            ] = python_name
    return dict(alias_map)


def _node_is_nullable(node: dict[str, Any]) -> bool:
    if node.get("nullable") is True:
        return True
    schema_type = node.get("type")
    if isinstance(schema_type, list) and "null" in schema_type:
        return True
    any_of = node.get("anyOf")
    if isinstance(any_of, list) and any(
        isinstance(branch, dict) and branch.get("type") == "null" for branch in any_of
    ):
        return True
    return False


def analyze_schema_semantics(
    schema: dict[str, Any],
    model: type[BaseModel] | None = None,
) -> SchemaSemantics:
    """Walk a raw JSON Schema and record nullable/alias/extension/list paths."""

    nullable_paths: list[str] = []
    additional: dict[str, str] = {}
    nested_lists: list[str] = []
    ref_count = 0

    def walk(node: Any, path: tuple[str | int, ...]) -> None:
        nonlocal ref_count
        if isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, (*path, index))
            return
        if not isinstance(node, dict):
            return
        pointer = _json_pointer(path)
        if "$ref" in node:
            ref_count += 1
        if _node_is_nullable(node) and pointer:
            nullable_paths.append(pointer)
        if "additionalProperties" in node:
            ap = node["additionalProperties"]
            if ap is True:
                policy = "any"
            elif ap is False:
                policy = "forbidden"
            elif isinstance(ap, dict):
                ap_type = ap.get("type", "schema")
                policy = f"schema:{ap_type}"
                walk(ap, (*path, "additionalProperties"))
            else:
                policy = repr(ap)
            if pointer:
                additional[pointer] = policy
        if node.get("type") == "array" or (
            isinstance(node.get("type"), list) and "array" in node.get("type", [])
        ):
            items = node.get("items")
            item_is_object = isinstance(items, dict) and (
                isinstance(items.get("properties"), dict)
                or isinstance(items.get("$ref"), str)
                or items.get("type") == "object"
            )
            if item_is_object and pointer:
                nested_lists.append(pointer)
            if isinstance(items, dict):
                walk(items, (*path, "items"))
        properties = node.get("properties")
        if isinstance(properties, dict):
            for key, child in properties.items():
                walk(child, (*path, "properties", key))
        for keyword in ("$defs", "definitions"):
            defs = node.get(keyword)
            if isinstance(defs, dict):
                for key, child in defs.items():
                    walk(child, (*path, keyword, key))
        for keyword in ("anyOf", "oneOf", "allOf", "prefixItems"):
            children = node.get(keyword)
            if isinstance(children, list):
                for index, child in enumerate(children):
                    walk(child, (*path, keyword, index))
        if "items" in node and not (node.get("type") == "array"):
            walk(node["items"], (*path, "items"))

    walk(schema, ())
    return SchemaSemantics(
        nullable_paths=tuple(nullable_paths),
        alias_wire_fields=_field_alias_map(model, schema),
        additional_properties=additional,
        nested_list_paths=tuple(nested_lists),
        ref_count=ref_count,
        schema_title=schema.get("title")
        if isinstance(schema.get("title"), str)
        else None,
    )


# ---------------------------------------------------------------------------
# Schema transforms
# ---------------------------------------------------------------------------


def _inline_local_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local ``#/$defs/...`` references in a copied schema.

    Refs are resolved in a first pass while ``$defs`` is still present, then
    the definition tables are removed in a second pass. Cycles are preserved
    as ``$ref`` back-references instead of expanding infinitely. Mirrors the
    ref-inlining the Gemini dialect requires.
    """

    root = schema

    def resolve_ref(ref: str) -> dict[str, Any] | None:
        if not ref.startswith("#/"):
            return None
        target: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, dict) and part in target:
                target = target[part]
            else:
                return None
        return target if isinstance(target, dict) else None

    def resolve(node: Any, active: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [resolve(child, active) for child in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/") and ref not in active:
            target = resolve_ref(ref)
            if target is not None:
                merged = copy_json_schema(target)
                extra = {k: v for k, v in node.items() if k != "$ref"}
                merged.update(copy_json_schema(extra))
                return resolve(merged, active | {ref})
        for key, value in list(node.items()):
            node[key] = resolve(value, active)
        return node

    def strip_defs(node: Any) -> None:
        if isinstance(node, list):
            for child in node:
                strip_defs(child)
            return
        if not isinstance(node, dict):
            return
        for key in ("$defs", "definitions"):
            node.pop(key, None)
        for value in node.values():
            strip_defs(value)

    resolved = resolve(root, frozenset())
    strip_defs(resolved)
    return resolved


def _convert_nullable(
    node: dict[str, Any], style: NullableStyle, transforms: list[str]
) -> None:
    """Convert the Pydantic ``anyOf:[T, null]`` nullable encoding in place."""

    any_of = node.get("anyOf")
    if not (isinstance(any_of, list) and len(any_of) == 2):
        return
    null_branches = [
        b for b in any_of if isinstance(b, dict) and b.get("type") == "null"
    ]
    non_null = [
        b for b in any_of if not (isinstance(b, dict) and b.get("type") == "null")
    ]
    if len(null_branches) != 1 or len(non_null) != 1:
        return
    target = non_null[0]

    if style is NullableStyle.KEEP_ANY_OF:
        return
    transforms.append(f"nullable:{style.value}")
    if style is NullableStyle.KEYWORD:
        # Gemini idiom: flatten the non-null branch and add nullable: true.
        node.pop("anyOf", None)
        for key, value in target.items():
            node.setdefault(key, copy_json_schema(value))
        node["nullable"] = True
    elif style is NullableStyle.TYPE_ARRAY:
        node.pop("anyOf", None)
        for key, value in target.items():
            node.setdefault(key, copy_json_schema(value))
        schema_type = node.get("type")
        if isinstance(schema_type, str):
            node["type"] = [schema_type, "null"]
        elif not isinstance(schema_type, list):
            # Complex branch ($ref/object): keep an explicit null union via
            # type array is impossible; fall back to anyOf with null.
            node["anyOf"] = [target, {"type": "null"}]
            transforms[-1] = "nullable:keep_any_of_complex"


def _apply_nullable_style(schema: dict[str, Any], style: NullableStyle) -> None:
    transforms: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for child in node:
                walk(child)
            return
        if not isinstance(node, dict):
            return
        _convert_nullable(node, style, transforms)
        for value in node.values():
            walk(value)

    walk(schema)


def _apply_strict_shape(schema: dict[str, Any]) -> None:
    """Apply OpenAI strict-object rules using the library's proven helper.

    The helper copies again and raises ``ValueError`` for arbitrary mapping
    schemas that strict mode cannot represent; we translate that into
    :class:`SchemaCompatibilityError` with a stable reason.
    """

    try:
        from instructor.v2.providers.openai.schema import make_strict_schema

        strict = make_strict_schema(schema)
    except ValueError as exc:
        raise SchemaCompatibilityError(
            f"Schema cannot be made strict for this dialect: {exc}",
            reason="strict_unsupported_schema",
        ) from exc
    schema.clear()
    schema.update(strict)


def adapt_schema(
    schema: dict[str, Any] | type[BaseModel],
    rules: SchemaTransformRules | None = None,
    *,
    model: type[BaseModel] | None = None,
) -> AdaptedSchema:
    """Return a copied, dialect-shaped schema plus a transformation report.

    ``schema`` may be a raw JSON Schema dict or a Pydantic model. The input
    is never mutated.
    """

    rules = rules or SchemaTransformRules()
    resolved_model = model
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        resolved_model = schema
        raw = raw_model_json_schema(schema)
    else:
        raw = schema
    semantics = analyze_schema_semantics(raw, resolved_model)
    working = copy_json_schema(raw)
    transforms: list[str] = []
    notes: list[str] = []

    if rules.inline_refs:
        working = _inline_local_refs(working)
        transforms.append("inline_local_refs")
    if rules.gemini_keyword_nullable or rules.nullable is NullableStyle.KEYWORD:
        _apply_nullable_style(working, NullableStyle.KEYWORD)
        if "nullable:keyword" not in transforms:
            transforms.append("nullable_keyword")
    elif rules.nullable is NullableStyle.TYPE_ARRAY:
        _apply_nullable_style(working, NullableStyle.TYPE_ARRAY)
        transforms.append("nullable_type_array")
    if rules.strict_object:
        _apply_strict_shape(working)
        transforms.append("strict_object")
        if semantics.additional_properties:
            narrowed = [
                path
                for path, policy in semantics.additional_properties.items()
                if policy
                in {
                    "any",
                    "schema:object",
                    "schema:string",
                    "schema:integer",
                    "schema:number",
                    "schema:boolean",
                    "schema:array",
                }
            ]
            if narrowed:
                notes.append(
                    "strict dialect forces additionalProperties=false; original "
                    f"extension policy at {narrowed} is reported in semantics"
                )
    if not transforms:
        transforms.append("raw_passthrough")

    return AdaptedSchema(
        schema=working,
        transforms=transforms,
        notes=notes,
        semantics=semantics,
    )


def minimal_compatible_schema(
    model: type[BaseModel],
    dialect: SchemaDialect | str,
) -> AdaptedSchema:
    """Build the minimal schema shaping for ``dialect`` from a Pydantic model."""

    dialect = SchemaDialect(dialect) if isinstance(dialect, str) else dialect
    rules = _rules_for_dialect(dialect)
    return adapt_schema(model, rules, model=model)


def _rules_for_dialect(dialect: SchemaDialect) -> SchemaTransformRules:
    if dialect is SchemaDialect.OPENAI_STRICT_JSON_SCHEMA:
        return SchemaTransformRules(
            nullable=NullableStyle.KEEP_ANY_OF,
            strict_object=True,
            label="openai_strict_json_schema",
        )
    if dialect is SchemaDialect.OPENAI_STRICT_TOOLS:
        return SchemaTransformRules(
            nullable=NullableStyle.KEEP_ANY_OF,
            strict_object=True,
            label="openai_strict_tools",
        )
    if dialect in {SchemaDialect.OPENAI_TOOLS, SchemaDialect.OPENAI_JSON_PROMPT}:
        return SchemaTransformRules(label="openai_raw")
    if dialect is SchemaDialect.ANTHROPIC_TOOLS:
        return SchemaTransformRules(label="anthropic_raw")
    if dialect is SchemaDialect.ANTHROPIC_JSON_PROMPT:
        return SchemaTransformRules(label="anthropic_prompt")
    if dialect in {SchemaDialect.GEMINI_TOOLS, SchemaDialect.GEMINI_JSON_PROMPT}:
        return SchemaTransformRules(
            nullable=NullableStyle.KEYWORD,
            inline_refs=True,
            gemini_keyword_nullable=True,
            label="gemini_dialect",
        )
    if dialect in {SchemaDialect.GENAI_TOOLS, SchemaDialect.GENAI_JSON}:
        return SchemaTransformRules(
            nullable=NullableStyle.KEYWORD,
            inline_refs=True,
            gemini_keyword_nullable=True,
            label="genai_dialect",
        )
    return SchemaTransformRules(label="generic_prompt")


# ---------------------------------------------------------------------------
# Provider capability profiles
# ---------------------------------------------------------------------------

_OPENAI_FAMILY_FEATURES = frozenset(
    {
        SchemaFeature.TOOL_CALLS,
        SchemaFeature.STRICT_TOOLS,
        SchemaFeature.JSON_SCHEMA_FORMAT,
        SchemaFeature.STRICT_JSON_SCHEMA,
        SchemaFeature.JSON_OBJECT,
        SchemaFeature.JSON_PROMPT_SCHEMA,
        SchemaFeature.NULLABLE_ANY_OF,
        SchemaFeature.NULLABLE_TYPE_ARRAY,
        SchemaFeature.ADDITIONAL_PROPERTIES_FALSE,
        SchemaFeature.ADDITIONAL_PROPERTIES_SCHEMA,
        SchemaFeature.ADDITIONAL_PROPERTIES_ANY,
        SchemaFeature.ALIAS_WIRE_KEYS,
        SchemaFeature.REF_DEFS,
        SchemaFeature.NESTED_OBJECTS,
        SchemaFeature.NESTED_ARRAYS,
        SchemaFeature.ALL_FIELDS_REQUIRED,
        SchemaFeature.NON_NULL_UNIONS,
    }
)
_OPENAI_COMPAT_FEATURES = frozenset(
    {
        SchemaFeature.TOOL_CALLS,
        SchemaFeature.JSON_SCHEMA_FORMAT,
        SchemaFeature.JSON_OBJECT,
        SchemaFeature.JSON_PROMPT_SCHEMA,
        SchemaFeature.NULLABLE_ANY_OF,
        SchemaFeature.NULLABLE_TYPE_ARRAY,
        SchemaFeature.ADDITIONAL_PROPERTIES_FALSE,
        SchemaFeature.ADDITIONAL_PROPERTIES_SCHEMA,
        SchemaFeature.ADDITIONAL_PROPERTIES_ANY,
        SchemaFeature.ALIAS_WIRE_KEYS,
        SchemaFeature.REF_DEFS,
        SchemaFeature.NESTED_OBJECTS,
        SchemaFeature.NESTED_ARRAYS,
    }
)
_ANTHROPIC_FEATURES = frozenset(
    {
        SchemaFeature.TOOL_CALLS,
        SchemaFeature.JSON_PROMPT_SCHEMA,
        SchemaFeature.NULLABLE_ANY_OF,
        SchemaFeature.NULLABLE_TYPE_ARRAY,
        SchemaFeature.ADDITIONAL_PROPERTIES_FALSE,
        SchemaFeature.ADDITIONAL_PROPERTIES_SCHEMA,
        SchemaFeature.ADDITIONAL_PROPERTIES_ANY,
        SchemaFeature.ALIAS_WIRE_KEYS,
        SchemaFeature.REF_DEFS,
        SchemaFeature.NESTED_OBJECTS,
        SchemaFeature.NESTED_ARRAYS,
        SchemaFeature.NON_NULL_UNIONS,
    }
)
_GEMINI_FEATURES = frozenset(
    {
        SchemaFeature.TOOL_CALLS,
        SchemaFeature.JSON_PROMPT_SCHEMA,
        SchemaFeature.NULLABLE_KEYWORD,
        SchemaFeature.ADDITIONAL_PROPERTIES_FALSE,
        SchemaFeature.ALIAS_WIRE_KEYS,
        SchemaFeature.NESTED_OBJECTS,
        SchemaFeature.NESTED_ARRAYS,
    }
)
_GENAI_FEATURES = frozenset(
    {
        SchemaFeature.TOOL_CALLS,
        SchemaFeature.JSON_SCHEMA_FORMAT,
        SchemaFeature.JSON_PROMPT_SCHEMA,
        SchemaFeature.NULLABLE_KEYWORD,
        SchemaFeature.NULLABLE_ANY_OF,
        SchemaFeature.ADDITIONAL_PROPERTIES_FALSE,
        SchemaFeature.ALIAS_WIRE_KEYS,
        SchemaFeature.NESTED_OBJECTS,
        SchemaFeature.NESTED_ARRAYS,
    }
)
_GENERIC_FEATURES = frozenset(
    {
        SchemaFeature.JSON_PROMPT_SCHEMA,
        SchemaFeature.NULLABLE_ANY_OF,
        SchemaFeature.ADDITIONAL_PROPERTIES_ANY,
        SchemaFeature.ALIAS_WIRE_KEYS,
        SchemaFeature.NESTED_OBJECTS,
        SchemaFeature.NESTED_ARRAYS,
    }
)


@dataclass(frozen=True)
class CapabilityProfile:
    """Static, probeable capability description for a provider family."""

    provider: str
    family: str
    label: str
    features: frozenset[SchemaFeature]
    # Concrete tier used for each compatibility level by default.
    level_tiers: Mapping[CompatLevel, RequestTier]
    # Explicit one-step downgrade map for concrete tiers (the runner uses the
    # single mapped fallback and never chains further).
    downgrade_map: Mapping[RequestTier, RequestTier | None]
    # Map of instructor Mode value (``Mode.<NAME>.value``) to the tier to use.
    mode_tiers: Mapping[str, RequestTier] = field(default_factory=dict)
    system_field: str = "messages"  # "messages" (system message) or "system"
    extraction_flavor: str = "openai"
    aliases: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def supports(self, feature: SchemaFeature | str) -> bool:
        if isinstance(feature, str):
            try:
                feature = SchemaFeature(feature)
            except ValueError:
                return False
        return feature in self.features

    def tier_for_mode(self, mode: Any, strict: bool | None = None) -> RequestTier:
        """Resolve the preferred concrete tier for an instructor ``Mode``."""

        mode_value: str | None = None
        mode_name: str | None = None
        if mode is not None:
            mode_value = getattr(mode, "value", None) or str(mode)
            mode_name = getattr(mode, "name", None)
        if mode_value and mode_value in self.mode_tiers:
            tier = self.mode_tiers[mode_value]
        elif mode_name and mode_name in _MODE_NAME_TO_TIER:
            tier = _MODE_NAME_TO_TIER[mode_name]
        else:
            tier = self.level_tiers[CompatLevel.STRICT if strict else CompatLevel.TOOLS]
        if (
            strict is True
            and tier is RequestTier.TOOLS
            and self.supports(SchemaFeature.STRICT_TOOLS)
        ):
            tier = RequestTier.STRICT_TOOLS
        if (
            strict is True
            and tier is RequestTier.JSON_PROMPT
            and self.supports(SchemaFeature.STRICT_JSON_SCHEMA)
        ):
            tier = RequestTier.STRICT_JSON_SCHEMA
        if strict is False and tier is RequestTier.STRICT_TOOLS:
            tier = RequestTier.TOOLS
        if strict is False and tier is RequestTier.STRICT_JSON_SCHEMA:
            tier = RequestTier.JSON_PROMPT
        return tier

    def fallback_for(self, tier: RequestTier) -> RequestTier | None:
        return self.downgrade_map.get(tier)


def _mode_value(name: str) -> str:
    """Return the string value of an instructor Mode without importing it."""

    values = {
        "TOOLS": "tool_call",
        "TOOLS_STRICT": "tools_strict",
        "JSON": "json_mode",
        "JSON_O1": "json_o1",
        "JSON_SCHEMA": "json_schema_mode",
        "MD_JSON": "markdown_json_mode",
        "FUNCTIONS": "function_call",
        "PARALLEL_TOOLS": "parallel_tool_call",
        "ANTHROPIC_TOOLS": "anthropic_tools",
        "ANTHROPIC_JSON": "anthropic_json",
        "ANTHROPIC_PARALLEL_TOOLS": "anthropic_parallel_tools",
        "GEMINI_JSON": "gemini_json",
        "GEMINI_TOOLS": "gemini_tools",
        "GENAI_TOOLS": "genai_tools",
        "GENAI_JSON": "genai_json",
        "GENAI_STRUCTURED_OUTPUTS": "genai_structured_outputs",
        "VERTEXAI_TOOLS": "vertexai_tools",
        "VERTEXAI_JSON": "vertexai_json",
        "AZURE_TOOLS": "azure_tools",
        "AZURE_JSON": "azure_json",
    }
    return values[name]


_MODE_NAME_TO_TIER: dict[str, RequestTier] = {
    "TOOLS": RequestTier.TOOLS,
    "TOOLS_STRICT": RequestTier.STRICT_TOOLS,
    "FUNCTIONS": RequestTier.TOOLS,
    "PARALLEL_TOOLS": RequestTier.TOOLS,
    "JSON": RequestTier.JSON_PROMPT,
    "JSON_SCHEMA": RequestTier.STRICT_JSON_SCHEMA,
    "JSON_O1": RequestTier.STRICT_JSON_SCHEMA,
    "MD_JSON": RequestTier.JSON_PROMPT,
    "ANTHROPIC_TOOLS": RequestTier.TOOLS,
    "ANTHROPIC_JSON": RequestTier.JSON_PROMPT,
    "ANTHROPIC_PARALLEL_TOOLS": RequestTier.TOOLS,
    "GEMINI_TOOLS": RequestTier.GEMINI_TOOLS,
    "GEMINI_JSON": RequestTier.JSON_PROMPT,
    "GENAI_TOOLS": RequestTier.GENAI_TOOLS,
    "GENAI_JSON": RequestTier.GENAI_JSON,
    "GENAI_STRUCTURED_OUTPUTS": RequestTier.GENAI_JSON,
    "VERTEXAI_TOOLS": RequestTier.GEMINI_TOOLS,
    "VERTEXAI_JSON": RequestTier.JSON_PROMPT,
    "AZURE_TOOLS": RequestTier.TOOLS,
    "AZURE_JSON": RequestTier.JSON_PROMPT,
}


def _openai_profile() -> CapabilityProfile:
    return CapabilityProfile(
        provider="openai",
        family="openai",
        label="OpenAI Chat Completions (strict structured outputs + tools + JSON)",
        features=_OPENAI_FAMILY_FEATURES,
        level_tiers={
            CompatLevel.STRICT: RequestTier.STRICT_JSON_SCHEMA,
            CompatLevel.TOOLS: RequestTier.TOOLS,
            CompatLevel.JSON: RequestTier.JSON_PROMPT,
        },
        downgrade_map={
            RequestTier.STRICT_JSON_SCHEMA: RequestTier.TOOLS,
            RequestTier.STRICT_TOOLS: RequestTier.TOOLS,
            RequestTier.TOOLS: RequestTier.JSON_PROMPT,
            RequestTier.JSON_PROMPT: None,
        },
        mode_tiers={
            _mode_value("TOOLS"): RequestTier.TOOLS,
            _mode_value("TOOLS_STRICT"): RequestTier.STRICT_TOOLS,
            _mode_value("FUNCTIONS"): RequestTier.TOOLS,
            _mode_value("PARALLEL_TOOLS"): RequestTier.TOOLS,
            _mode_value("JSON"): RequestTier.JSON_PROMPT,
            _mode_value("JSON_SCHEMA"): RequestTier.STRICT_JSON_SCHEMA,
            _mode_value("JSON_O1"): RequestTier.STRICT_JSON_SCHEMA,
            _mode_value("MD_JSON"): RequestTier.JSON_PROMPT,
            _mode_value("AZURE_TOOLS"): RequestTier.TOOLS,
            _mode_value("AZURE_JSON"): RequestTier.JSON_PROMPT,
        },
        extraction_flavor="openai",
        aliases=("openai", "openai-v1", "azure", "azure_openai", "azure-openai"),
        notes=(
            "Strict tiers force all properties required and additionalProperties=false.",
        ),
    )


def _openai_compat_profile(
    provider: str, aliases: tuple[str, ...]
) -> CapabilityProfile:
    return CapabilityProfile(
        provider=provider,
        family="openai_compat",
        label=f"OpenAI-compatible chat provider: {provider}",
        features=_OPENAI_COMPAT_FEATURES,
        level_tiers={
            CompatLevel.STRICT: RequestTier.STRICT_TOOLS,
            CompatLevel.TOOLS: RequestTier.TOOLS,
            CompatLevel.JSON: RequestTier.JSON_PROMPT,
        },
        downgrade_map={
            RequestTier.STRICT_TOOLS: RequestTier.TOOLS,
            RequestTier.STRICT_JSON_SCHEMA: RequestTier.TOOLS,
            RequestTier.TOOLS: RequestTier.JSON_PROMPT,
            RequestTier.JSON_PROMPT: None,
        },
        mode_tiers={
            _mode_value("TOOLS"): RequestTier.TOOLS,
            _mode_value("JSON"): RequestTier.JSON_PROMPT,
            _mode_value("JSON_SCHEMA"): RequestTier.STRICT_JSON_SCHEMA,
            _mode_value("MD_JSON"): RequestTier.JSON_PROMPT,
            _mode_value("PARALLEL_TOOLS"): RequestTier.TOOLS,
        },
        extraction_flavor="openai",
        aliases=aliases,
        notes=(
            "Gateways vary in strict-schema and response_format support; "
            "runtime rejection drives the single safe downgrade."
        ),
    )


def _anthropic_profile() -> CapabilityProfile:
    return CapabilityProfile(
        provider="anthropic",
        family="anthropic",
        label="Anthropic Messages (tool_use + prompt JSON)",
        features=_ANTHROPIC_FEATURES,
        level_tiers={
            CompatLevel.STRICT: RequestTier.TOOLS,
            CompatLevel.TOOLS: RequestTier.TOOLS,
            CompatLevel.JSON: RequestTier.JSON_PROMPT,
        },
        downgrade_map={
            RequestTier.TOOLS: RequestTier.JSON_PROMPT,
            RequestTier.STRICT_TOOLS: RequestTier.JSON_PROMPT,
            RequestTier.JSON_PROMPT: None,
        },
        mode_tiers={
            _mode_value("ANTHROPIC_TOOLS"): RequestTier.TOOLS,
            _mode_value("ANTHROPIC_JSON"): RequestTier.JSON_PROMPT,
            _mode_value("ANTHROPIC_PARALLEL_TOOLS"): RequestTier.TOOLS,
            _mode_value("TOOLS"): RequestTier.TOOLS,
            _mode_value("JSON"): RequestTier.JSON_PROMPT,
        },
        system_field="system",
        extraction_flavor="anthropic",
        aliases=("anthropic", "claude"),
        notes=(
            "Anthropic tool input_schema accepts standard JSON Schema; the "
            "JSON fallback carries the schema in the system prompt."
        ),
    )


def _gemini_profile() -> CapabilityProfile:
    return CapabilityProfile(
        provider="gemini",
        family="gemini",
        label="Google Gemini legacy generativeai (function declarations + JSON prompt)",
        features=_GEMINI_FEATURES,
        level_tiers={
            CompatLevel.STRICT: RequestTier.GEMINI_TOOLS,
            CompatLevel.TOOLS: RequestTier.GEMINI_TOOLS,
            CompatLevel.JSON: RequestTier.JSON_PROMPT,
        },
        downgrade_map={
            RequestTier.GEMINI_TOOLS: RequestTier.JSON_PROMPT,
            RequestTier.JSON_PROMPT: None,
        },
        mode_tiers={
            _mode_value("GEMINI_TOOLS"): RequestTier.GEMINI_TOOLS,
            _mode_value("GEMINI_JSON"): RequestTier.JSON_PROMPT,
            _mode_value("TOOLS"): RequestTier.GEMINI_TOOLS,
            _mode_value("MD_JSON"): RequestTier.JSON_PROMPT,
        },
        extraction_flavor="gemini",
        aliases=(
            "gemini",
            "generative-ai",
            "generativeai",
            "google.generativeai",
        ),
        notes=(
            "Gemini Schema lacks $ref/anyOf; Optional is encoded as "
            "{..., nullable: true} after inlining."
        ),
    )


def _genai_profile() -> CapabilityProfile:
    return CapabilityProfile(
        provider="genai",
        family="genai",
        label="Google GenAI SDK (function calling + response_schema JSON)",
        features=_GENAI_FEATURES,
        level_tiers={
            CompatLevel.STRICT: RequestTier.GENAI_TOOLS,
            CompatLevel.TOOLS: RequestTier.GENAI_TOOLS,
            CompatLevel.JSON: RequestTier.GENAI_JSON,
        },
        downgrade_map={
            RequestTier.GENAI_TOOLS: RequestTier.GENAI_JSON,
            RequestTier.GENAI_JSON: RequestTier.JSON_PROMPT,
            RequestTier.JSON_PROMPT: None,
        },
        mode_tiers={
            _mode_value("GENAI_TOOLS"): RequestTier.GENAI_TOOLS,
            _mode_value("GENAI_JSON"): RequestTier.GENAI_JSON,
            _mode_value("GENAI_STRUCTURED_OUTPUTS"): RequestTier.GENAI_JSON,
            _mode_value("TOOLS"): RequestTier.GENAI_TOOLS,
            _mode_value("JSON"): RequestTier.GENAI_JSON,
        },
        extraction_flavor="genai",
        aliases=("genai", "google-genai", "google.genai", "vertexai", "vertex"),
        notes=(
            "GenAI structured JSON uses config.response_mime_type plus "
            "config.response_schema; the prompt tier is the last resort."
        ),
    )


def _generic_profile() -> CapabilityProfile:
    return CapabilityProfile(
        provider="generic",
        family="generic",
        label="Unknown provider (prompt-embedded JSON Schema only)",
        features=_GENERIC_FEATURES,
        level_tiers={
            CompatLevel.STRICT: RequestTier.JSON_PROMPT,
            CompatLevel.TOOLS: RequestTier.JSON_PROMPT,
            CompatLevel.JSON: RequestTier.JSON_PROMPT,
        },
        downgrade_map={RequestTier.JSON_PROMPT: None},
        extraction_flavor="generic",
        aliases=(),
        notes=(
            "No dialect assumptions: embed the schema in the prompt and "
            "parse JSON from the content."
        ),
    )


_PROVIDER_CAPABILITY_PROFILES: dict[str, CapabilityProfile] = {
    p.provider: p
    for p in (
        _openai_profile(),
        _openai_compat_profile("groq", ("groq",)),
        _openai_compat_profile("fireworks", ("fireworks", "fireworks-ai")),
        _openai_compat_profile("cerebras", ("cerebras",)),
        _openai_compat_profile("xai", ("xai", "grok")),
        _openai_compat_profile("together", ("together", "togetherai")),
        _openai_compat_profile("anyscale", ("anyscale",)),
        _openai_compat_profile("deepseek", ("deepseek",)),
        _openai_compat_profile("databricks", ("databricks",)),
        _openai_compat_profile("openrouter", ("openrouter",)),
        _openai_compat_profile("perplexity", ("perplexity",)),
        _openai_compat_profile("mistral", ("mistral", "mistralai")),
        _openai_compat_profile("writer", ("writer",)),
        _anthropic_profile(),
        _gemini_profile(),
        _genai_profile(),
        _generic_profile(),
    )
}

# The shipped matrix is process-wide immutable data; per-instance overrides
# live on :class:`CapabilityProbe`, never in this global mapping.
PROVIDER_CAPABILITY_PROFILES: Mapping[str, CapabilityProfile] = MappingProxyType(
    _PROVIDER_CAPABILITY_PROFILES
)

_ALIAS_TO_PROFILE: dict[str, str] = {}
for _profile in PROVIDER_CAPABILITY_PROFILES.values():
    for _alias in (_profile.provider, *_profile.aliases):
        _ALIAS_TO_PROFILE[_alias.lower()] = _profile.provider
# Canonical family aliases that should resolve to the richest profile.
_ALIAS_TO_PROFILE.setdefault("openai", "openai")
_ALIAS_TO_PROFILE.setdefault("anthropic", "anthropic")
_ALIAS_TO_PROFILE.setdefault("claude", "anthropic")
_ALIAS_TO_PROFILE.setdefault("gemini", "gemini")
_ALIAS_TO_PROFILE.setdefault("google", "genai")
_ALIAS_TO_PROFILE.setdefault("genai", "genai")


def _normalize_provider_name(provider: Any) -> str:
    if provider is None:
        return "generic"
    value = getattr(provider, "value", None)
    name = getattr(provider, "name", None)
    candidate = str(value or provider).strip().lower()
    if candidate in _ALIAS_TO_PROFILE:
        return _ALIAS_TO_PROFILE[candidate]
    if name and name.lower() in _ALIAS_TO_PROFILE:
        return _ALIAS_TO_PROFILE[name.lower()]
    # Model strings like "openai/gpt-4o" or "anthropic/claude-..."
    if "/" in candidate:
        head = candidate.split("/", 1)[0]
        if head in _ALIAS_TO_PROFILE:
            return _ALIAS_TO_PROFILE[head]
    # Tolerate dotted SDK paths.
    for token in candidate.replace(".", "/").split("/"):
        if token in _ALIAS_TO_PROFILE:
            return _ALIAS_TO_PROFILE[token]
    return "generic"


def get_capability_profile(
    provider: Any = "openai",
    mode: Any = None,  # noqa: ARG001 - mode is part of the stable probe signature
) -> CapabilityProfile:
    """Return the static capability profile for ``provider`` (and optional mode).

    Unknown providers receive the conservative generic JSON-prompt profile.
    ``mode`` does not change the feature set but is accepted for symmetry with
    :func:`probe_capabilities`; mode-specific tier selection happens in
    :meth:`CapabilityProfile.tier_for_mode`.
    """

    key = _normalize_provider_name(provider)
    return PROVIDER_CAPABILITY_PROFILES.get(
        key, PROVIDER_CAPABILITY_PROFILES["generic"]
    )


# Backwards/descriptive alias used by callers that think in terms of a matrix.
get_capabilities = get_capability_profile


@dataclass(frozen=True)
class CapabilityReport:
    """The resolved, probeable capability description for one route."""

    provider: str
    requested_provider: str
    mode: str | None
    profile: CapabilityProfile
    dialect_features: tuple[str, ...]
    tier_chain: tuple[RequestTier, ...]
    source: str = "static"
    observed: tuple[str, ...] = ()
    probe_error: str | None = None

    @property
    def features(self) -> frozenset[SchemaFeature]:
        return self.profile.features

    def supports(self, feature: SchemaFeature | str) -> bool:
        return self.profile.supports(feature)


class CapabilityProbe:
    """Resolve and optionally live-probe provider capabilities.

    The static matrix is always available and is the default answer. A live
    probe only runs when the caller supplies a ``live_sender`` and explicitly
    requests it; the probe sends one tiny request and never performs a
    downgrade or retry itself.
    """

    def __init__(self, profiles: Mapping[str, CapabilityProfile] | None = None) -> None:
        self._profiles: dict[str, CapabilityProfile] = dict(
            PROVIDER_CAPABILITY_PROFILES
        )
        if profiles:
            self._profiles.update(profiles)
        self._cache: dict[tuple[str, str | None], CapabilityReport] = {}
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def profile_for(self, provider: Any, mode: Any = None) -> CapabilityProfile:  # noqa: ARG002
        key = _normalize_provider_name(provider)
        return self._profiles.get(key, self._profiles["generic"])

    def probe(
        self,
        provider: Any = "openai",
        mode: Any = None,
        *,
        live_sender: Callable[[CompatibleRequest], Any] | None = None,
        probe_request: CompatibleRequest | None = None,
    ) -> CapabilityReport:
        requested = str(getattr(provider, "value", provider) or provider)
        profile = self.profile_for(provider, mode)
        mode_value = getattr(mode, "value", None) or (
            str(mode) if mode is not None else None
        )
        cache_key = (profile.provider, mode_value)
        cached = self._cache.get(cache_key)
        if cached is not None and live_sender is None:
            return cached

        chain = tuple(
            tier
            for level in CompatLevel
            for tier in (profile.level_tiers.get(level),)
            if tier is not None
        )
        report = CapabilityReport(
            provider=profile.provider,
            requested_provider=requested,
            mode=mode_value,
            profile=profile,
            dialect_features=tuple(sorted(f.value for f in profile.features)),
            tier_chain=chain,
        )

        if live_sender is not None:
            observed: list[str] = []
            probe_error: str | None = None
            request = probe_request
            if request is None:
                # Minimal probe: the smallest model exercising one required field.
                class _ProbeModel(BaseModel):
                    value: int

                request = build_compatible_request(
                    _ProbeModel,
                    tier=profile.level_tiers[CompatLevel.STRICT],
                    provider=profile.provider,
                )
            try:
                live_sender(request)
            except Exception as exc:  # noqa: BLE001 - probe must report, not raise
                classification = classify_rejection(exc)
                observed.append(f"rejected:{classification.kind.value}")
                probe_error = f"{type(exc).__name__}: {exc}"[:500]
            else:
                observed.append("primary_accepted")
            report = CapabilityReport(
                **{
                    **report.__dict__,
                    "source": "live",
                    "observed": tuple(observed),
                    "probe_error": probe_error,
                }
            )
        self._cache[cache_key] = report
        return report

    def close(self) -> ReleaseResult:
        """Drop any cached reports; the probe owns no other resources.

        Idempotent: a second call returns ``already_released=True``.
        """

        if self._closed:
            return ReleaseResult(
                resource="capability-probe",
                released=False,
                already_released=True,
                detail="probe already closed",
            )
        self._closed = True
        count = len(self._cache)
        self._cache.clear()
        return ReleaseResult(
            resource="capability-probe",
            released=True,
            already_released=False,
            detail=f"cleared {count} reports",
        )


def probe_capabilities(
    provider: Any = "openai",
    mode: Any = None,
    *,
    live_sender: Callable[[CompatibleRequest], Any] | None = None,
) -> CapabilityReport:
    """Functional entry point for :class:`CapabilityProbe`."""

    return CapabilityProbe().probe(provider, mode, live_sender=live_sender)


# ---------------------------------------------------------------------------
# Rejection classification
# ---------------------------------------------------------------------------


_SCHEMA_MESSAGE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"json[\s_-]?schema",
        r"response_format",
        r"response[_-]?schema",
        r"input[_-]?schema",
        r"function[\s_-]?declarations?",
        r"function\.parameters",
        r"tool_choice",
        r"additional[\s_-]?properties",
        r"\$ref|\banyof\b|\boneof\b|\ballof\b",
        r"nullable",
        r"invalid (?:json )?schema|schema (?:is )?(?:invalid|malformed|not valid|unsupported)",
        r"invalid value at '[^']*(?:tools|schema|parameters|response_schema|function)",
        r"(?:invalid|unsupported|unknown|unexpected|malformed)[^.\n]{0,48}\btools?\b",
        r"\btools?\b[^.\n]{0,48}(?:invalid|unsupported|not supported|unknown|unexpected|malformed|cannot|must )",
        r"(?:unknown|unexpected|unsupported|invalid)[^.\n]{0,40}(?:parameter|field|key|argument|property|keyword)",
        r"\bparameters\b[^.\n]{0,60}(?:schema|invalid|unsupported|not supported)",
        r"\bstrict\b[^.\n]{0,60}(?:schema|mode|parameter|requires|must|not supported|unsupported|invalid)",
    )
)

_AUTH_CLASS_NAMES = {"AuthenticationError", "PermissionDenied", "Unauthorized"}
_RATE_CLASS_NAMES = {"RateLimitError", "TooManyRequests", "ResourceExhausted"}
_TIMEOUT_CLASS_NAMES = {
    "APITimeoutError",
    "TimeoutError",
    "ReadTimeout",
    "ConnectTimeout",
    "TimeoutException",
    "DeadlineExceeded",
}
_NETWORK_CLASS_NAMES = {
    "APIConnectionError",
    "ConnectionError",
    "ConnectError",
    "NetworkError",
    "ConnectionResetError",
    "ConnectionRefusedError",
}
_AUTH_MESSAGE = re.compile(
    r"invalid\s+api[\s_-]?key|api[\s_-]?key|unauthorized|authentication|authenticate|"
    r"forbidden|permission denied|invalid[\s_-]?token|access denied|credentials",
    re.IGNORECASE,
)
_RATE_MESSAGE = re.compile(
    r"rate[\s_-]?limit|too many requests|quota exceeded|resource exhausted|"
    r"requests per (?:minute|second)|throttl",
    re.IGNORECASE,
)


def _error_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        for failed in getattr(current, "failed_attempts", None) or ():
            inner = getattr(failed, "exception", None)
            if isinstance(inner, BaseException):
                stack.append(inner)
        cause = current.__cause__ or current.__context__
        if isinstance(cause, BaseException):
            stack.append(cause)
    return chain


def _status_code(error: BaseException) -> int | None:
    for attr in ("status_code", "status"):
        value = getattr(error, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(error, "response", None)
    if response is not None:
        for attr in ("status_code", "status"):
            value = getattr(response, attr, None)
            if isinstance(value, int):
                return value
    code = getattr(error, "code", None)
    if isinstance(code, int):
        return code
    # google-auth / grpc status enums may expose an integer `.code` via status.
    status = getattr(error, "status", None)
    code_attr = getattr(status, "code", None)
    if isinstance(code_attr, int):
        return code_attr
    return None


def _error_message(error: BaseException) -> str:
    parts = [str(error)]
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            for key in ("message", "type", "code", "param"):
                value = err.get(key)
                if value:
                    parts.append(str(value))
        else:
            parts.append(str(body))
    return "\n".join(parts)


def _classify_one(error: BaseException) -> RejectionClassification | None:
    class_name = type(error).__name__
    status = _status_code(error)
    message = _error_message(error)
    provider_code = getattr(error, "code", None)
    if not isinstance(provider_code, str):
        body = getattr(error, "body", None)
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            provider_code = body["error"].get("code") or body["error"].get("type")
        else:
            provider_code = None

    if class_name in _AUTH_CLASS_NAMES or status in {401, 403}:
        return RejectionClassification(
            RejectionKind.AUTHENTICATION,
            False,
            status,
            str(provider_code) if provider_code else None,
            class_name,
            "authentication or authorization failure",
        )
    if (
        class_name in _RATE_CLASS_NAMES
        or status == 429
        or _RATE_MESSAGE.search(message)
    ):
        return RejectionClassification(
            RejectionKind.RATE_LIMIT,
            False,
            status,
            str(provider_code) if provider_code else None,
            class_name,
            "rate limit or quota exhaustion",
        )
    if class_name in _TIMEOUT_CLASS_NAMES or status in {408, 504}:
        return RejectionClassification(
            RejectionKind.TIMEOUT,
            False,
            status,
            str(provider_code) if provider_code else None,
            class_name,
            "request timed out",
        )
    if class_name in _NETWORK_CLASS_NAMES:
        return RejectionClassification(
            RejectionKind.NETWORK,
            False,
            status,
            str(provider_code) if provider_code else None,
            class_name,
            "network/connection failure",
        )
    if isinstance(status, int) and 500 <= status < 600:
        return RejectionClassification(
            RejectionKind.SERVER_ERROR,
            False,
            status,
            str(provider_code) if provider_code else None,
            class_name,
            "provider server error",
        )

    schema_match = any(pattern.search(message) for pattern in _SCHEMA_MESSAGE_PATTERNS)
    if schema_match and (status is None or status in {400, 409, 422}):
        return RejectionClassification(
            RejectionKind.SCHEMA_INCOMPATIBLE,
            True,
            status,
            str(provider_code) if provider_code else None,
            class_name,
            "provider explicitly rejected the schema/tool dialect",
        )
    if isinstance(status, int) and 400 <= status < 500:
        if _AUTH_MESSAGE.search(message):
            return RejectionClassification(
                RejectionKind.AUTHENTICATION,
                False,
                status,
                str(provider_code) if provider_code else None,
                class_name,
                "authentication or authorization failure",
            )
        return RejectionClassification(
            RejectionKind.REQUEST_INVALID,
            False,
            status,
            str(provider_code) if provider_code else None,
            class_name,
            "provider rejected the request for a reason other than schema compatibility",
        )
    if schema_match:
        return RejectionClassification(
            RejectionKind.SCHEMA_INCOMPATIBLE,
            True,
            status,
            str(provider_code) if provider_code else None,
            class_name,
            "provider explicitly rejected the schema/tool dialect",
        )
    return None


def classify_rejection(exc: BaseException) -> RejectionClassification:
    """Classify a raised provider/SDK error for degradation decisions.

    The exception chain (including ``InstructorRetryException`` wrapped causes
    and recorded failed attempts) is inspected. Authentication and rate-limit
    errors are never reported as schema incompatibilities.
    """

    if isinstance(exc, asyncio.CancelledError):
        return RejectionClassification(
            RejectionKind.CANCELLED,
            False,
            None,
            None,
            type(exc).__name__,
            "execution was cancelled",
        )

    classifications = [
        classification
        for error in _error_chain(exc)
        if (classification := _classify_one(error)) is not None
    ]
    if classifications:
        # Precedence: safety-relevant non-schema classes win over a schema
        # mention in a wrapped/secondary error.
        precedence = (
            RejectionKind.AUTHENTICATION,
            RejectionKind.RATE_LIMIT,
            RejectionKind.CANCELLED,
            RejectionKind.TIMEOUT,
            RejectionKind.NETWORK,
            RejectionKind.SERVER_ERROR,
            RejectionKind.SCHEMA_INCOMPATIBLE,
            RejectionKind.REQUEST_INVALID,
            RejectionKind.UNKNOWN,
        )
        classifications.sort(key=lambda c: precedence.index(c.kind))
        return classifications[0]

    return RejectionClassification(
        RejectionKind.UNKNOWN,
        False,
        None,
        None,
        type(exc).__name__,
        f"no recognizable provider rejection signature in {type(exc).__name__}",
    )


def is_schema_incompatible_rejection(exc: BaseException) -> bool:
    """Return ``True`` only for an explicit schema-dialect rejection."""

    return classify_rejection(exc).kind is RejectionKind.SCHEMA_INCOMPATIBLE


# ---------------------------------------------------------------------------
# Request model and builders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractionHint:
    """Where to read the structured payload from a provider response."""

    location: str  # tool_call_arguments | tool_call_input | message_content_json | response_json
    flavor: str = "openai"
    tool_name: str | None = None
    argument_format: str = "json_string"  # json_string | json_object


@dataclass
class CompatibleRequest:
    """A minimal, provider-dialect-shaped request ready for a sender."""

    tier: RequestTier
    dialect: SchemaDialect
    level: CompatLevel
    provider: str
    payload: dict[str, Any]
    schema_path: str
    schema: dict[str, Any]
    transforms: tuple[str, ...]
    semantics: SchemaSemantics
    extraction: ExtractionHint
    mode: str | None = None
    label: str = ""

    def summary(self) -> dict[str, Any]:
        """JSON-safe, mutation-free summary for events and records."""

        return {
            "provider": self.provider,
            "tier": self.tier.value,
            "level": self.level.value,
            "dialect": self.dialect.value,
            "schema_path": self.schema_path,
            "transforms": list(self.transforms),
            "mode": self.mode,
            "payload_keys": sorted(self.payload.keys()),
            "tool_name": self.extraction.tool_name,
        }


def _schema_instruction(schema: dict[str, Any], *, fence: bool = False) -> str:
    rendered = _json_dumps(schema)
    if fence:
        body = f"```json\n{rendered}\n```"
    else:
        body = rendered
    return (
        "You must respond with exactly one JSON object that validates against "
        "the following JSON Schema. Return only the JSON object itself; do not "
        "wrap it in markdown fences or add commentary.\n\n"
        f"JSON Schema:\n{body}"
    )


def _json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _split_system_messages(
    messages: Sequence[dict[str, Any]],
) -> tuple[str | list[Any] | None, list[dict[str, Any]]]:
    system_parts: list[str] = []
    chat: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, str):
                system_parts.append(content)
            elif content is not None:
                system_parts.append(_json_dumps(content))
        else:
            chat.append(dict(message))
    system: str | None = "\n\n".join(part for part in system_parts if part) or None
    return system, chat


def _with_system_message(
    messages: Sequence[dict[str, Any]], instruction: str, *, field: str
) -> dict[str, Any]:
    if field == "system":
        existing, chat = _split_system_messages(messages)
        system = f"{existing}\n\n{instruction}" if existing else instruction
        return {"system": system, "messages": chat}
    prepared = [dict(m) for m in messages]
    for index, message in enumerate(prepared):
        if message.get("role") == "system" and isinstance(message.get("content"), str):
            prepared[index] = {
                **message,
                "content": f"{message['content']}\n\n{instruction}",
            }
            return {"messages": prepared}
    prepared.insert(0, {"role": "system", "content": instruction})
    return {"messages": prepared}


def _base_payload(
    *,
    model_name: str | None,
    extra_kwargs: Mapping[str, Any] | None,
    messages: Sequence[dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload: dict[str, Any] = dict(extra_kwargs or {})
    if model_name is not None:
        payload["model"] = model_name
    base_messages = (
        list(messages)
        if messages is not None
        else [{"role": "user", "content": "Extract the structured response."}]
    )
    return payload, base_messages


def _build_openai_style(
    model: type[BaseModel],
    tier: RequestTier,
    profile: CapabilityProfile,
    *,
    messages: Sequence[dict[str, Any]] | None,
    model_name: str | None,
    extra_kwargs: Mapping[str, Any] | None,
    strict: bool | None,
    mode_value: str | None,
) -> CompatibleRequest:
    payload, base_messages = _base_payload(
        model_name=model_name, extra_kwargs=extra_kwargs, messages=messages
    )
    name = model.__name__

    if tier is RequestTier.STRICT_JSON_SCHEMA:
        adapted = minimal_compatible_schema(
            model, SchemaDialect.OPENAI_STRICT_JSON_SCHEMA
        )
        schema = adapted.schema
        definition: dict[str, Any] = {"name": name, "schema": schema, "strict": True}
        payload["messages"] = list(base_messages)
        payload["response_format"] = {"type": "json_schema", "json_schema": definition}
        return CompatibleRequest(
            tier=tier,
            dialect=SchemaDialect.OPENAI_STRICT_JSON_SCHEMA,
            level=CompatLevel.STRICT,
            provider=profile.provider,
            payload=payload,
            schema_path="response_format.json_schema.schema",
            schema=schema,
            transforms=tuple(adapted.transforms),
            semantics=adapted.semantics,
            extraction=ExtractionHint(
                "message_content_json", "openai", name, "json_string"
            ),
            mode=mode_value,
            label="openai strict json_schema response_format",
        )

    if tier in {RequestTier.STRICT_TOOLS, RequestTier.TOOLS}:
        is_strict = tier is RequestTier.STRICT_TOOLS or bool(strict)
        dialect = (
            SchemaDialect.OPENAI_STRICT_TOOLS
            if is_strict
            else SchemaDialect.OPENAI_TOOLS
        )
        # Reuse the established OpenAI function-schema generator so the tool
        # parameter document (docstring enrichment, required set, no top-level
        # title) stays identical to the existing response_model tool path.
        from instructor.v2.providers.openai.schema import generate_openai_schema

        openai_function = generate_openai_schema(model)
        rules = SchemaTransformRules(
            nullable=NullableStyle.KEEP_ANY_OF,
            strict_object=is_strict,
            label="openai_strict_tools" if is_strict else "openai_tools",
        )
        adapted = adapt_schema(openai_function["parameters"], rules, model=model)
        parameters = adapted.schema
        function: dict[str, Any] = {
            "name": openai_function["name"],
            "description": openai_function.get("description")
            or f"Extract `{name}` with all required parameters.",
            "parameters": parameters,
        }
        if is_strict:
            function["strict"] = True
        payload["messages"] = list(base_messages)
        payload["tools"] = [{"type": "function", "function": function}]
        payload["tool_choice"] = {
            "type": "function",
            "function": {"name": openai_function["name"]},
        }
        return CompatibleRequest(
            tier=tier
            if tier is not RequestTier.TOOLS or not is_strict
            else RequestTier.TOOLS,
            dialect=dialect,
            level=CompatLevel.STRICT if is_strict else CompatLevel.TOOLS,
            provider=profile.provider,
            payload=payload,
            schema_path="tools[0].function.parameters",
            schema=parameters,
            transforms=tuple(adapted.transforms),
            semantics=adapted.semantics,
            extraction=ExtractionHint(
                "tool_call_arguments",
                "openai",
                openai_function["name"],
                "json_string",
            ),
            mode=mode_value,
            label=f"openai {'strict ' if is_strict else ''}tools",
        )

    # JSON prompt / json_object fallback.
    adapted = minimal_compatible_schema(model, SchemaDialect.OPENAI_JSON_PROMPT)
    instruction = _schema_instruction(adapted.schema)
    payload.update(_with_system_message(base_messages, instruction, field="messages"))
    if profile.supports(SchemaFeature.JSON_OBJECT):
        payload["response_format"] = {"type": "json_object"}
    return CompatibleRequest(
        tier=RequestTier.JSON_PROMPT,
        dialect=SchemaDialect.OPENAI_JSON_PROMPT,
        level=CompatLevel.JSON,
        provider=profile.provider,
        payload=payload,
        schema_path="messages[role=system].content",
        schema=adapted.schema,
        transforms=tuple(adapted.transforms),
        semantics=adapted.semantics,  # type: ignore[arg-type]
        extraction=ExtractionHint(
            "message_content_json", "openai", name, "json_string"
        ),
        mode=mode_value,
        label="openai JSON prompt fallback",
    )


def _build_anthropic(
    model: type[BaseModel],
    tier: RequestTier,
    profile: CapabilityProfile,
    *,
    messages: Sequence[dict[str, Any]] | None,
    model_name: str | None,
    extra_kwargs: Mapping[str, Any] | None,
    mode_value: str | None,
) -> CompatibleRequest:
    payload, base_messages = _base_payload(
        model_name=model_name, extra_kwargs=extra_kwargs, messages=messages
    )
    name = model.__name__
    if tier is RequestTier.TOOLS:
        adapted = minimal_compatible_schema(model, SchemaDialect.ANTHROPIC_TOOLS)
        input_schema = adapted.schema
        system, chat = _split_system_messages(base_messages)
        if system:
            payload["system"] = system
        payload["messages"] = chat
        payload["tools"] = [
            {
                "name": name,
                "description": (model.__doc__ or "").strip().split("\n\n")[0]
                or f"Extract `{name}`.",
                "input_schema": input_schema,
            }
        ]
        payload.setdefault(
            "tool_choice",
            {"type": "tool", "name": name, "disable_parallel_tool_use": True},
        )
        return CompatibleRequest(
            tier=RequestTier.TOOLS,
            dialect=SchemaDialect.ANTHROPIC_TOOLS,
            level=CompatLevel.TOOLS,
            provider=profile.provider,
            payload=payload,
            schema_path="tools[0].input_schema",
            schema=input_schema,
            transforms=tuple(adapted.transforms),
            semantics=adapted.semantics,
            extraction=ExtractionHint(
                "tool_call_input", "anthropic", name, "json_object"
            ),
            mode=mode_value,
            label="anthropic tool_use",
        )

    adapted = minimal_compatible_schema(model, SchemaDialect.ANTHROPIC_JSON_PROMPT)
    instruction = _schema_instruction(adapted.schema)
    payload.update(_with_system_message(base_messages, instruction, field="system"))
    return CompatibleRequest(
        tier=RequestTier.JSON_PROMPT,
        dialect=SchemaDialect.ANTHROPIC_JSON_PROMPT,
        level=CompatLevel.JSON,
        provider=profile.provider,
        payload=payload,
        schema_path="system",
        schema=adapted.schema,
        transforms=tuple(adapted.transforms),
        semantics=adapted.semantics,  # type: ignore[arg-type]
        extraction=ExtractionHint(
            "message_content_json", "anthropic", name, "json_string"
        ),
        mode=mode_value,
        label="anthropic JSON prompt",
    )


def _build_gemini(
    model: type[BaseModel],
    tier: RequestTier,
    profile: CapabilityProfile,
    *,
    messages: Sequence[dict[str, Any]] | None,
    model_name: str | None,
    extra_kwargs: Mapping[str, Any] | None,
    mode_value: str | None,
    genai: bool,
) -> CompatibleRequest:
    payload, base_messages = _base_payload(
        model_name=model_name, extra_kwargs=extra_kwargs, messages=messages
    )
    name = model.__name__
    tool_tier = RequestTier.GENAI_TOOLS if genai else RequestTier.GEMINI_TOOLS
    tool_dialect = SchemaDialect.GENAI_TOOLS if genai else SchemaDialect.GEMINI_TOOLS

    if tier is tool_tier:
        adapted = minimal_compatible_schema(model, tool_dialect)
        parameters = adapted.schema
        declaration = {
            "name": name,
            "description": (model.__doc__ or "").strip().split("\n\n")[0]
            or f"Extract `{name}`.",
            "parameters": parameters,
        }
        contents = [
            {
                "role": "user" if m.get("role") != "assistant" else "model",
                "parts": [{"text": m.get("content", "")}],
            }
            for m in base_messages
            if isinstance(m, dict) and m.get("role") != "system"
        ]
        if genai:
            payload["contents"] = contents
            payload["config"] = {"tools": [{"function_declarations": [declaration]}]}
            schema_path = "config.tools[0].function_declarations[0].parameters"
            dialect = SchemaDialect.GENAI_TOOLS
            flavor = "genai"
        else:
            payload["contents"] = contents
            payload["tools"] = [{"function_declarations": [declaration]}]
            schema_path = "tools[0].function_declarations[0].parameters"
            dialect = SchemaDialect.GEMINI_TOOLS
            flavor = "gemini"
        return CompatibleRequest(
            tier=tool_tier,
            dialect=dialect,
            level=CompatLevel.TOOLS,
            provider=profile.provider,
            payload=payload,
            schema_path=schema_path,
            schema=parameters,
            transforms=tuple(adapted.transforms),
            semantics=adapted.semantics,
            extraction=ExtractionHint("tool_call_input", flavor, name, "json_object"),
            mode=mode_value,
            label=f"{flavor} function declarations",
        )

    if genai and tier is RequestTier.GENAI_JSON:
        adapted = minimal_compatible_schema(model, SchemaDialect.GENAI_JSON)
        contents = [
            {
                "role": "user" if m.get("role") != "assistant" else "model",
                "parts": [{"text": m.get("content", "")}],
            }
            for m in base_messages
            if isinstance(m, dict) and m.get("role") != "system"
        ]
        payload["contents"] = contents
        payload["config"] = {
            "response_mime_type": "application/json",
            "response_schema": adapted.schema,
        }
        return CompatibleRequest(
            tier=RequestTier.GENAI_JSON,
            dialect=SchemaDialect.GENAI_JSON,
            level=CompatLevel.JSON,
            provider=profile.provider,
            payload=payload,
            schema_path="config.response_schema",
            schema=adapted.schema,
            transforms=tuple(adapted.transforms),
            semantics=adapted.semantics,
            extraction=ExtractionHint(
                "message_content_json", "genai", name, "json_string"
            ),
            mode=mode_value,
            label="genai response_schema JSON",
        )

    # Plain prompt JSON for Gemini/GenAI (last resort).
    adapted = minimal_compatible_schema(model, SchemaDialect.GEMINI_JSON_PROMPT)
    instruction = _schema_instruction(adapted.schema)
    system, chat = _split_system_messages(base_messages)
    text_messages = list(chat)
    if system:
        text_messages.insert(
            0, {"role": "system", "content": f"{system}\n\n{instruction}"}
        )
    else:
        text_messages.insert(0, {"role": "system", "content": instruction})
    contents = [
        {
            "role": "user" if m.get("role") != "assistant" else "model",
            "parts": [
                {
                    "text": m.get("content", "")
                    if isinstance(m.get("content"), str)
                    else _json_dumps(m.get("content"))
                }
            ],
        }
        for m in text_messages
    ]
    if genai:
        payload["contents"] = contents
        payload["config"] = {"response_mime_type": "application/json"}
        dialect = SchemaDialect.GENAI_JSON
    else:
        payload["contents"] = contents
        payload["generation_config"] = {"response_mime_type": "application/json"}
        dialect = SchemaDialect.GEMINI_JSON_PROMPT
    return CompatibleRequest(
        tier=RequestTier.JSON_PROMPT,
        dialect=dialect,
        level=CompatLevel.JSON,
        provider=profile.provider,
        payload=payload,
        schema_path="contents[].parts[].text(system instruction)",
        schema=adapted.schema,
        transforms=tuple(adapted.transforms),
        semantics=adapted.semantics,  # type: ignore[arg-type]
        extraction=ExtractionHint(
            "message_content_json",
            "gemini" if not genai else "genai",
            name,
            "json_string",
        ),
        mode=mode_value,
        label=f"{'genai' if genai else 'gemini'} JSON prompt",
    )


def build_compatible_request(
    response_model: type[BaseModel],
    tier: RequestTier | CompatLevel | str | None = None,
    *,
    provider: Any = "openai",
    mode: Any = None,
    messages: Sequence[dict[str, Any]] | None = None,
    model_name: str | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
    strict: bool | None = None,
) -> CompatibleRequest:
    """Build the minimal compatible request for ``response_model``.

    Args:
        response_model: Pydantic model carrying the extraction contract.
        tier: Explicit :class:`RequestTier`/:class:`CompatLevel` (or value
            string). When omitted it is resolved from ``mode`` and the
            provider profile.
        provider: Provider name, :class:`~instructor.utils.providers.Provider`
            or ``"provider/model"`` string.
        mode: Optional instructor ``Mode`` (enum or value).
        messages: Chat messages; a minimal placeholder is used when omitted.
        model_name: Optional concrete model id placed in ``payload["model"]``.
        extra_kwargs: Caller kwargs merged into the payload before structural
            keys (tools/response_format/messages) are set.
        strict: Force strict/non-strict shaping for tool/JSON-schema tiers.
    """

    profile = get_capability_profile(provider, mode)
    mode_value = getattr(mode, "value", None) or (
        str(mode) if mode is not None else None
    )

    if tier is None:
        resolved_tier = profile.tier_for_mode(mode, strict)
    elif isinstance(tier, CompatLevel):
        resolved_tier = profile.level_tiers[tier]
    elif isinstance(tier, RequestTier):
        resolved_tier = tier
    else:
        text = str(tier)
        try:
            resolved_tier = RequestTier(text)
        except ValueError:
            try:
                level = CompatLevel(text)
                resolved_tier = profile.level_tiers[level]
            except ValueError:
                raise ValueError(f"Unknown tier/level: {tier!r}") from None

    family = profile.family
    if family == "anthropic":
        return _build_anthropic(
            response_model,
            resolved_tier,
            profile,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            mode_value=mode_value,
        )
    if family == "gemini":
        return _build_gemini(
            response_model,
            resolved_tier,
            profile,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            mode_value=mode_value,
            genai=False,
        )
    if family == "genai":
        return _build_gemini(
            response_model,
            resolved_tier,
            profile,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            mode_value=mode_value,
            genai=True,
        )
    # openai and openai_compat share the chat-completions wire shape.
    return _build_openai_style(
        response_model,
        resolved_tier,
        profile,
        messages=messages,
        model_name=model_name,
        extra_kwargs=extra_kwargs,
        strict=strict,
        mode_value=mode_value,
    )


# Alias with the task vocabulary.
build_minimal_compatible_request = build_compatible_request
make_compatible_request = build_compatible_request


@dataclass
class CompatPlan:
    """The primary request and the single safe degraded retry."""

    model: type[BaseModel]
    provider: str
    mode: str | None
    report: CapabilityReport
    primary: CompatibleRequest
    fallback: CompatibleRequest | None
    max_degradations: int = 1

    @property
    def chain(self) -> tuple[RequestTier, ...]:
        return self.report.tier_chain


def _build_request_or_none(
    response_model: type[BaseModel],
    tier: RequestTier,
    *,
    provider: Any,
    mode: Any,
    messages: Sequence[dict[str, Any]] | None,
    model_name: str | None,
    extra_kwargs: Mapping[str, Any] | None,
    strict: bool | None,
) -> CompatibleRequest | None:
    try:
        return build_compatible_request(
            response_model,
            tier,
            provider=provider,
            mode=mode,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            strict=strict,
        )
    except SchemaCompatibilityError:
        # The schema cannot be shaped for this tier (e.g. strict mode with an
        # arbitrary mapping). Callers use the next dialect instead.
        return None


def build_compat_plan(
    response_model: type[BaseModel],
    *,
    provider: Any = "openai",
    mode: Any = None,
    messages: Sequence[dict[str, Any]] | None = None,
    model_name: str | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
    strict: bool | None = None,
    tier: RequestTier | CompatLevel | str | None = None,
    probe: CapabilityProbe | None = None,
) -> CompatPlan:
    """Build a :class:`CompatPlan` with exactly one planned fallback request.

    If the requested primary tier cannot represent the model statically (for
    example strict schemas containing arbitrary ``dict`` mappings), the plan
    selects the next buildable tier as its primary. That is capability-based
    planning, distinct from the single runtime downgrade performed after an
    explicit provider rejection.
    """

    probe = probe or CapabilityProbe()
    report = probe.probe(provider, mode)
    profile = report.profile

    requested = (
        build_compatible_request(
            response_model,
            tier,
            provider=provider,
            mode=mode,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            strict=strict,
        )
        if tier is not None
        else None
    )

    if requested is not None:
        primary = requested
    else:
        start_tier = profile.tier_for_mode(mode, strict)
        primary = _build_request_or_none(
            response_model,
            start_tier,
            provider=provider,
            mode=mode,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            strict=strict,
        )
        cursor = start_tier
        while primary is None:
            next_tier = profile.fallback_for(cursor)
            if next_tier is None or next_tier == cursor:
                raise SchemaCompatibilityError(
                    f"No compatible request tier could represent {response_model.__name__} "
                    f"for provider {profile.provider!r}",
                    reason="no_compatible_tier",
                )
            primary = _build_request_or_none(
                response_model,
                next_tier,
                provider=provider,
                mode=mode,
                messages=messages,
                model_name=model_name,
                extra_kwargs=extra_kwargs,
                strict=False,
            )
            cursor = next_tier

    fallback_tier = profile.fallback_for(primary.tier)
    fallback: CompatibleRequest | None = None
    if fallback_tier is not None and fallback_tier != primary.tier:
        fallback = _build_request_or_none(
            response_model,
            fallback_tier,
            provider=provider,
            mode=mode,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            strict=False,
        )
    return CompatPlan(
        model=response_model,
        provider=profile.provider,
        mode=getattr(mode, "value", None) or (str(mode) if mode is not None else None),
        report=report,
        primary=primary,
        fallback=fallback,
    )


build_request_plan = build_compat_plan


# ---------------------------------------------------------------------------
# Response extraction and validation
# ---------------------------------------------------------------------------


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _get_attr_or_key(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _iter_content_blocks(response: Any) -> list[Any]:
    content = _get_attr_or_key(response, "content")
    if isinstance(content, list):
        return content
    choices = _get_attr_or_key(response, "choices")
    if isinstance(choices, list) and choices:
        message = _get_attr_or_key(choices[0], "message")
        msg_content = _get_attr_or_key(message, "content")
        if isinstance(msg_content, list):
            return msg_content
    candidates = _get_attr_or_key(response, "candidates")
    if isinstance(candidates, list) and candidates:
        candidate_content = _get_attr_or_key(candidates[0], "content")
        parts = _get_attr_or_key(candidate_content, "parts")
        if isinstance(parts, list):
            return parts
    return []


def extract_json_text(
    response: Any, request: CompatibleRequest | ExtractionHint
) -> str | None:
    """Extract the JSON payload (as text or a JSON object string) from a reply.

    Duck-typed across OpenAI chat, Anthropic Messages and Gemini/GenAI
    response shapes. Returns ``None`` when no structured payload is found.
    """

    hint = request.extraction if isinstance(request, CompatibleRequest) else request
    flavor = hint.flavor
    tool_name = hint.tool_name

    # 1. OpenAI-style chat completion tool calls.
    choices = _get_attr_or_key(response, "choices")
    if isinstance(choices, list) and choices:
        message = _get_attr_or_key(choices[0], "message")
        tool_calls = _get_attr_or_key(message, "tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            chosen = None
            for call in tool_calls:
                function = _get_attr_or_key(call, "function")
                name = _get_attr_or_key(function, "name")
                if tool_name is None or name == tool_name:
                    chosen = function
                    break
            if chosen is None:
                chosen = _get_attr_or_key(tool_calls[0], "function")
            arguments = _get_attr_or_key(chosen, "arguments")
            if isinstance(arguments, str) and arguments.strip():
                return arguments
            if arguments is not None:
                return _json_dumps(arguments)
        content = _get_attr_or_key(message, "content")
        if isinstance(content, str) and content.strip():
            return _strip_code_fence(content)

    # 2. Anthropic / Gemini content blocks.
    blocks = _iter_content_blocks(response)
    tool_input: Any = None
    text_parts: list[str] = []
    for block in blocks:
        block_type = _get_attr_or_key(block, "type")
        if (
            block_type == "tool_use"
            or _get_attr_or_key(block, "input") is not None
            and (_get_attr_or_key(block, "name") is not None and flavor == "anthropic")
        ):
            name = _get_attr_or_key(block, "name")
            if tool_name is None or name == tool_name:
                tool_input = _get_attr_or_key(block, "input")
                break
        function_call = _get_attr_or_key(block, "function_call")
        if function_call is not None:
            name = _get_attr_or_key(function_call, "name")
            if tool_name is None or name == tool_name:
                args = _get_attr_or_key(function_call, "args")
                if args is None and hasattr(function_call, "to_dict"):
                    try:
                        args = function_call.to_dict().get("args")  # type: ignore[attr-defined]
                    except Exception:  # noqa: BLE001
                        args = None
                if isinstance(args, str):
                    return args
                if args is not None:
                    return _json_dumps(args)
        text = _get_attr_or_key(block, "text")
        if isinstance(text, str) and text:
            text_parts.append(text)

    if tool_input is not None:
        if isinstance(tool_input, str):
            return tool_input
        return _json_dumps(tool_input)
    if text_parts:
        return _strip_code_fence("\n".join(text_parts))

    # 3. Raw string response.
    if isinstance(response, str) and response.strip():
        return _strip_code_fence(response)

    # 4. Dict response that already is the payload.
    if isinstance(response, Mapping):
        for key in ("json", "data", "parsed"):
            value = response.get(key)
            if isinstance(value, (dict, list)):
                return _json_dumps(value)
            if isinstance(value, str):
                return value
    return None


def parse_response_model(
    response: Any,
    request: CompatibleRequest,
    response_model: type[T],
    *,
    context: dict[str, Any] | None = None,
    strict: bool | None = None,
) -> T:
    """Extract the payload from ``response`` and validate it with Pydantic.

    Field aliases are honored because validation goes through
    :meth:`BaseModel.model_validate_json` / :meth:`BaseModel.model_validate`.
    """

    payload_text = extract_json_text(response, request)
    if payload_text is None:
        raise ValueError(
            f"Could not locate a JSON payload for tier {request.tier.value} "
            f"(schema path {request.schema_path})"
        )
    try:
        return response_model.model_validate_json(
            payload_text, context=context, strict=strict
        )
    except Exception:
        # The extracted text may itself be a JSON object string; pydantic
        # handles that. Re-raise with context for the runner's record.
        raise


# ---------------------------------------------------------------------------
# Events and outcomes
# ---------------------------------------------------------------------------


class CompatListener(Protocol):
    def __call__(self, event: CompatEvent) -> None: ...


@dataclass(frozen=True)
class CompatEvent:
    type: CompatEventType
    at: float
    message: str
    attempt: int | None = None
    tier: str | None = None
    data: Mapping[str, Any] = field(default_factory=dict)


class EventBus:
    """Per-runner listener bus. No global state and no implicit subscriptions."""

    def __init__(self) -> None:
        self._listeners: list[CompatListener] = []

    @property
    def listeners(self) -> tuple[CompatListener, ...]:
        return tuple(self._listeners)

    def subscribe(self, listener: CompatListener) -> Callable[[], None]:
        self._listeners.append(listener)

        def unsubscribe() -> None:
            self.unsubscribe(listener)

        return unsubscribe

    def add(self, listener: CompatListener) -> None:
        self._listeners.append(listener)

    def unsubscribe(self, listener: CompatListener) -> bool:
        try:
            self._listeners.remove(listener)
        except ValueError:
            return False
        return True

    def clear(self) -> None:
        self._listeners.clear()

    def __len__(self) -> int:
        return len(self._listeners)

    def emit(self, event: CompatEvent) -> None:
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception as error:  # noqa: BLE001 - listeners must not break runs
                warnings.warn(
                    f"Error in compatibility event listener "
                    f"({type(error).__name__}): {error}",
                    stacklevel=2,
                )


@dataclass
class AttemptRecord:
    index: int
    tier: RequestTier
    dialect: SchemaDialect
    started_at: float
    finished_at: float | None = None
    status: str = "started"  # started | succeeded | rejected | error | cancelled
    request: CompatibleRequest | None = None
    response: Any = None
    error: Exception | None = None
    classification: RejectionClassification | None = None
    degraded_attempt: bool = False

    @property
    def elapsed(self) -> float | None:
        if self.finished_at is None:
            return None
        return self.finished_at - self.started_at


@dataclass
class CompatOutcome:
    """Observable terminal result of a compatibility execution."""

    status: OutcomeStatus
    model: type[BaseModel] | None = None
    value: Any = None
    response: Any = None
    attempts: list[AttemptRecord] = field(default_factory=list)
    degraded: bool = False
    degradation_classification: RejectionClassification | None = None
    error: Exception | None = None
    classification: RejectionClassification | None = None
    plan: CompatPlan | None = None
    events_emitted: int = 0

    @property
    def ok(self) -> bool:
        return self.status is OutcomeStatus.SUCCESS

    @property
    def cancelled(self) -> bool:
        return self.status is OutcomeStatus.CANCELLED

    def unwrap(self) -> Any:
        """Return the parsed value or raise the terminal error/cancellation."""

        if self.status is OutcomeStatus.SUCCESS:
            return self.value
        if self.status is OutcomeStatus.CANCELLED:
            raise asyncio.CancelledError("Compatibility execution was cancelled")
        if self.error is not None:
            raise self.error
        raise RuntimeError(f"Compatibility execution failed: {self.status.value}")


@dataclass(frozen=True)
class ReleaseResult:
    """Caller-confirmable result of releasing a runner/probe's resources."""

    resource: str
    released: bool
    already_released: bool
    detail: str = ""


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------


class Sender(Protocol):
    def __call__(self, request: CompatibleRequest) -> Any: ...


class AsyncSender(Protocol):
    async def __call__(self, request: CompatibleRequest) -> Any: ...


class _RunnerBase:
    def __init__(
        self,
        *,
        probe: CapabilityProbe | None = None,
        listeners: Sequence[CompatListener] = (),
        name: str = "capability-runner",
    ) -> None:
        self.name = name
        self._probe = probe or CapabilityProbe()
        self._bus = EventBus()
        for listener in listeners:
            self._bus.add(listener)
        self._closed = False
        self._release_result: ReleaseResult | None = None
        self.last_outcome: CompatOutcome | None = None
        self.run_count = 0
        self._events_emitted = 0

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def bus(self) -> EventBus:
        return self._bus

    @property
    def listeners(self) -> tuple[CompatListener, ...]:
        return self._bus.listeners

    def add_listener(self, listener: CompatListener) -> Callable[[], None]:
        if self._closed:
            raise RuntimeError(f"{self.name!r} is closed; cannot add listeners")
        return self._bus.subscribe(listener)

    def remove_listener(self, listener: CompatListener) -> bool:
        return self._bus.unsubscribe(listener)

    def _emit(self, event_type: CompatEventType, message: str, **data: Any) -> None:
        event = CompatEvent(
            type=event_type,
            at=time.monotonic(),
            message=message,
            data={k: v for k, v in data.items() if v is not None},
            attempt=data.get("attempt"),
            tier=data.get("tier"),
        )
        self._events_emitted += 1
        self._bus.emit(event)

    def build_plan(self, model: type[BaseModel], **kwargs: Any) -> CompatPlan:
        plan = build_compat_plan(model, probe=self._probe, **kwargs)
        self._emit(
            CompatEventType.PLAN_BUILT,
            f"Plan for {model.__name__} on {plan.provider}: "
            f"primary={plan.primary.tier.value}"
            + (
                f", fallback={plan.fallback.tier.value}"
                if plan.fallback
                else ", no fallback"
            ),
            tier=plan.primary.tier.value,
            provider=plan.provider,
            primary=plan.primary.summary(),
            fallback=plan.fallback.summary() if plan.fallback else None,
        )
        return plan

    def close(self) -> ReleaseResult:
        """Release the listener bus and mark the runner closed. Idempotent."""

        if self._closed:
            return ReleaseResult(
                resource=self.name,
                released=False,
                already_released=True,
                detail="runner already closed",
            )
        self._closed = True
        listener_count = len(self._bus)
        self._emit(
            CompatEventType.RELEASED,
            f"{self.name} released {listener_count} listener(s)",
            listeners_removed=listener_count,
        )
        self._bus.clear()
        self._release_result = ReleaseResult(
            resource=self.name,
            released=True,
            already_released=False,
            detail=f"listener bus cleared ({listener_count} listener(s)); no threads/tasks owned",
        )
        return self._release_result

    # Alias used by callers that prefer "release" vocabulary.
    def release(self) -> ReleaseResult:
        return self.close()

    def __enter__(self) -> _RunnerBase:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class CapabilityRunner(_RunnerBase):
    """Synchronous executor for :class:`CompatPlan` requests."""

    def run_plan(
        self,
        plan: CompatPlan,
        sender: Sender,
        *,
        response_model: type[BaseModel] | None = None,
        validation_context: dict[str, Any] | None = None,
        parse: bool | None = None,
    ) -> CompatOutcome:
        if self._closed:
            raise RuntimeError(f"{self.name!r} is closed")
        self.run_count += 1
        should_parse = response_model is not None if parse is None else parse
        outcome = self._execute(
            plan,
            sender,
            response_model=response_model,
            validation_context=validation_context,
            should_parse=should_parse,
        )
        outcome.events_emitted = self._events_emitted
        self.last_outcome = outcome
        return outcome

    def run(
        self,
        response_model: type[BaseModel],
        messages: Sequence[dict[str, Any]],
        sender: Sender,
        *,
        provider: Any = "openai",
        mode: Any = None,
        model_name: str | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
        strict: bool | None = None,
        tier: RequestTier | CompatLevel | str | None = None,
        response_model_parse: type[BaseModel] | None = None,
        validation_context: dict[str, Any] | None = None,
        parse: bool | None = None,
    ) -> CompatOutcome:
        plan = self.build_plan(
            response_model,
            provider=provider,
            mode=mode,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            strict=strict,
            tier=tier,
        )
        parse_model = response_model_parse or response_model
        return self.run_plan(
            plan,
            sender,
            response_model=parse_model,
            validation_context=validation_context,
            parse=parse,
        )

    def _execute(
        self,
        plan: CompatPlan,
        sender: Sender,
        *,
        response_model: type[BaseModel] | None,
        validation_context: dict[str, Any] | None,
        should_parse: bool,
    ) -> CompatOutcome:
        attempts: list[AttemptRecord] = []
        requests: list[tuple[int, CompatibleRequest, bool]] = [
            (0, plan.primary, False),
        ]
        if plan.fallback is not None:
            requests.append((1, plan.fallback, True))

        degradation_cls: RejectionClassification | None = None
        degraded = False
        terminal_error: Exception | None = None
        terminal_cls: RejectionClassification | None = None

        for index, request, is_fallback in requests:
            record = AttemptRecord(
                index=index,
                tier=request.tier,
                dialect=request.dialect,
                started_at=time.monotonic(),
                request=request,
                degraded_attempt=is_fallback,
            )
            attempts.append(record)
            self._emit(
                CompatEventType.ATTEMPT_STARTED,
                f"Attempt {index + 1} ({request.tier.value}) via {request.schema_path}",
                attempt=index,
                tier=request.tier.value,
                request=request.summary(),
                degraded=is_fallback,
            )
            try:
                response = sender(request)  # type: ignore[call-arg]
            except asyncio.CancelledError as exc:
                record.finished_at = time.monotonic()
                record.status = "cancelled"
                record.error = exc
                classification = classify_rejection(exc)
                record.classification = classification
                self._emit(
                    CompatEventType.ATTEMPT_FAILED,
                    f"Attempt {index + 1} cancelled",
                    attempt=index,
                    tier=request.tier.value,
                    classification=classification.kind.value,
                )
                outcome = CompatOutcome(
                    status=OutcomeStatus.CANCELLED,
                    model=plan.model,
                    attempts=attempts,
                    degraded=degraded,
                    degradation_classification=degradation_cls,
                    error=exc,
                    classification=classification,
                    plan=plan,
                )
                self._emit(
                    CompatEventType.OUTCOME_CANCELLED,
                    "Compatibility run cancelled",
                    attempt=index,
                    attempts=len(attempts),
                    degraded=degraded,
                )
                return outcome
            except Exception as exc:  # noqa: BLE001 - classified, never raw-crashed
                record.finished_at = time.monotonic()
                record.error = exc
                classification = classify_rejection(exc)
                record.classification = classification
                record.status = (
                    "rejected" if classification.degradation_eligible else "error"
                )
                self._emit(
                    CompatEventType.ATTEMPT_FAILED,
                    f"Attempt {index + 1} failed: {classification.kind.value}: "
                    f"{type(exc).__name__}",
                    attempt=index,
                    tier=request.tier.value,
                    classification=classification.kind.value,
                    status_code=classification.status_code,
                    degradation_eligible=classification.degradation_eligible,
                )
                terminal_error = exc
                terminal_cls = classification

                if (
                    index == 0
                    and is_fallback is False
                    and plan.fallback is not None
                    and classification.kind is RejectionKind.SCHEMA_INCOMPATIBLE
                ):
                    degradation_cls = classification
                    degraded = True
                    self._emit(
                        CompatEventType.DEGRADATION_SCHEDULED,
                        f"Explicit schema rejection on {request.tier.value}; "
                        f"degrading once to {plan.fallback.tier.value}",
                        attempt=index,
                        tier=request.tier.value,
                        fallback_tier=plan.fallback.tier.value,
                        reason=classification.reason,
                    )
                    continue
                break

            # The provider accepted the request.
            record.finished_at = time.monotonic()
            record.response = response
            record.status = "succeeded"
            self._emit(
                CompatEventType.ATTEMPT_SUCCEEDED,
                f"Attempt {index + 1} ({request.tier.value}) accepted",
                attempt=index,
                tier=request.tier.value,
                degraded=is_fallback,
            )

            value: Any = response
            if should_parse and response_model is not None:
                try:
                    value = parse_response_model(
                        response,
                        request,
                        response_model,
                        context=validation_context,
                    )
                except Exception as parse_exc:  # noqa: BLE001
                    record.status = "parse_failed"
                    record.error = parse_exc
                    parse_cls = RejectionClassification(
                        RejectionKind.UNKNOWN,
                        False,
                        None,
                        None,
                        type(parse_exc).__name__,
                        "response payload failed Pydantic validation",
                    )
                    record.classification = parse_cls
                    outcome = CompatOutcome(
                        status=OutcomeStatus.FAILED,
                        model=plan.model,
                        value=None,
                        response=response,
                        attempts=attempts,
                        degraded=degraded,
                        degradation_classification=degradation_cls,
                        error=parse_exc,
                        classification=parse_cls,
                        plan=plan,
                    )
                    self._emit(
                        CompatEventType.OUTCOME_FAILURE,
                        f"Response parsing/validation failed: {type(parse_exc).__name__}",
                        attempt=index,
                        tier=request.tier.value,
                        classification="validation",
                    )
                    return outcome

            outcome = CompatOutcome(
                status=OutcomeStatus.SUCCESS,
                model=plan.model,
                value=value,
                response=response,
                attempts=attempts,
                degraded=is_fallback or degraded,
                degradation_classification=degradation_cls,
                classification=terminal_cls,
                plan=plan,
            )
            self._emit(
                CompatEventType.OUTCOME_SUCCESS,
                f"Compatibility run succeeded via {request.tier.value}"
                + (" (degraded)" if outcome.degraded else ""),
                attempt=index,
                tier=request.tier.value,
                degraded=outcome.degraded,
                attempts=len(attempts),
            )
            return outcome

        # Exhausted the (at most two) attempts without success.
        outcome = CompatOutcome(
            status=OutcomeStatus.FAILED,
            model=plan.model,
            attempts=attempts,
            degraded=degraded,
            degradation_classification=degradation_cls,
            error=terminal_error,
            classification=terminal_cls,
            plan=plan,
        )
        self._emit(
            CompatEventType.OUTCOME_FAILURE,
            f"Compatibility run failed after {len(attempts)} attempt(s): "
            f"{terminal_cls.kind.value if terminal_cls else 'unknown'}",
            attempts=len(attempts),
            degraded=degraded,
            classification=terminal_cls.kind.value if terminal_cls else None,
        )
        return outcome


class AsyncCapabilityRunner(_RunnerBase):
    """Asynchronous executor; mirrors :class:`CapabilityRunner`."""

    async def run_plan(
        self,
        plan: CompatPlan,
        sender: AsyncSender,
        *,
        response_model: type[BaseModel] | None = None,
        validation_context: dict[str, Any] | None = None,
        parse: bool | None = None,
    ) -> CompatOutcome:
        if self._closed:
            raise RuntimeError(f"{self.name!r} is closed")
        self.run_count += 1
        should_parse = response_model is not None if parse is None else parse
        outcome = await self._execute(
            plan,
            sender,
            response_model=response_model,
            validation_context=validation_context,
            should_parse=should_parse,
        )
        outcome.events_emitted = self._events_emitted
        self.last_outcome = outcome
        return outcome

    async def run(
        self,
        response_model: type[BaseModel],
        messages: Sequence[dict[str, Any]],
        sender: AsyncSender,
        *,
        provider: Any = "openai",
        mode: Any = None,
        model_name: str | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
        strict: bool | None = None,
        tier: RequestTier | CompatLevel | str | None = None,
        response_model_parse: type[BaseModel] | None = None,
        validation_context: dict[str, Any] | None = None,
        parse: bool | None = None,
    ) -> CompatOutcome:
        plan = self.build_plan(
            response_model,
            provider=provider,
            mode=mode,
            messages=messages,
            model_name=model_name,
            extra_kwargs=extra_kwargs,
            strict=strict,
            tier=tier,
        )
        parse_model = response_model_parse or response_model
        return await self.run_plan(
            plan,
            sender,
            response_model=parse_model,
            validation_context=validation_context,
            parse=parse,
        )

    async def _execute(
        self,
        plan: CompatPlan,
        sender: AsyncSender,
        *,
        response_model: type[BaseModel] | None,
        validation_context: dict[str, Any] | None,
        should_parse: bool,
    ) -> CompatOutcome:
        attempts: list[AttemptRecord] = []
        requests: list[tuple[int, CompatibleRequest, bool]] = [
            (0, plan.primary, False),
        ]
        if plan.fallback is not None:
            requests.append((1, plan.fallback, True))

        degradation_cls: RejectionClassification | None = None
        degraded = False
        terminal_error: Exception | None = None
        terminal_cls: RejectionClassification | None = None
        current_task = asyncio.current_task()

        for index, request, is_fallback in requests:
            record = AttemptRecord(
                index=index,
                tier=request.tier,
                dialect=request.dialect,
                started_at=time.monotonic(),
                request=request,
                degraded_attempt=is_fallback,
            )
            attempts.append(record)
            self._emit(
                CompatEventType.ATTEMPT_STARTED,
                f"Attempt {index + 1} ({request.tier.value}) via {request.schema_path}",
                attempt=index,
                tier=request.tier.value,
                request=request.summary(),
                degraded=is_fallback,
            )
            try:
                response = await sender(request)
            except asyncio.CancelledError as exc:
                record.finished_at = time.monotonic()
                record.status = "cancelled"
                record.error = exc
                classification = classify_rejection(exc)
                record.classification = classification
                self._emit(
                    CompatEventType.ATTEMPT_FAILED,
                    f"Attempt {index + 1} cancelled",
                    attempt=index,
                    tier=request.tier.value,
                    classification=classification.kind.value,
                )
                outcome = CompatOutcome(
                    status=OutcomeStatus.CANCELLED,
                    model=plan.model,
                    attempts=attempts,
                    degraded=degraded,
                    degradation_classification=degradation_cls,
                    error=exc,
                    classification=classification,
                    plan=plan,
                )
                self._emit(
                    CompatEventType.OUTCOME_CANCELLED,
                    "Compatibility run cancelled",
                    attempt=index,
                    attempts=len(attempts),
                    degraded=degraded,
                )
                self.last_outcome = outcome
                # Genuine task cancellation must propagate so the caller's
                # cancellation contract is preserved. A CancelledError raised
                # by the sender itself while the task is not being cancelled
                # is delivered as a cancelled outcome.
                cancelling = getattr(current_task, "cancelling", lambda: 0)()
                if isinstance(cancelling, int) and cancelling > 0:
                    raise
                return outcome
            except Exception as exc:  # noqa: BLE001
                record.finished_at = time.monotonic()
                record.error = exc
                classification = classify_rejection(exc)
                record.classification = classification
                record.status = (
                    "rejected" if classification.degradation_eligible else "error"
                )
                self._emit(
                    CompatEventType.ATTEMPT_FAILED,
                    f"Attempt {index + 1} failed: {classification.kind.value}: "
                    f"{type(exc).__name__}",
                    attempt=index,
                    tier=request.tier.value,
                    classification=classification.kind.value,
                    status_code=classification.status_code,
                    degradation_eligible=classification.degradation_eligible,
                )
                terminal_error = exc
                terminal_cls = classification
                if (
                    index == 0
                    and not is_fallback
                    and plan.fallback is not None
                    and classification.kind is RejectionKind.SCHEMA_INCOMPATIBLE
                ):
                    degradation_cls = classification
                    degraded = True
                    self._emit(
                        CompatEventType.DEGRADATION_SCHEDULED,
                        f"Explicit schema rejection on {request.tier.value}; "
                        f"degrading once to {plan.fallback.tier.value}",
                        attempt=index,
                        tier=request.tier.value,
                        fallback_tier=plan.fallback.tier.value,
                        reason=classification.reason,
                    )
                    continue
                break

            record.finished_at = time.monotonic()
            record.response = response
            record.status = "succeeded"
            self._emit(
                CompatEventType.ATTEMPT_SUCCEEDED,
                f"Attempt {index + 1} ({request.tier.value}) accepted",
                attempt=index,
                tier=request.tier.value,
                degraded=is_fallback,
            )

            value: Any = response
            if should_parse and response_model is not None:
                try:
                    value = parse_response_model(
                        response,
                        request,
                        response_model,
                        context=validation_context,
                    )
                except Exception as parse_exc:  # noqa: BLE001
                    record.status = "parse_failed"
                    record.error = parse_exc
                    parse_cls = RejectionClassification(
                        RejectionKind.UNKNOWN,
                        False,
                        None,
                        None,
                        type(parse_exc).__name__,
                        "response payload failed Pydantic validation",
                    )
                    record.classification = parse_cls
                    outcome = CompatOutcome(
                        status=OutcomeStatus.FAILED,
                        model=plan.model,
                        response=response,
                        attempts=attempts,
                        degraded=degraded,
                        degradation_classification=degradation_cls,
                        error=parse_exc,
                        classification=parse_cls,
                        plan=plan,
                    )
                    self._emit(
                        CompatEventType.OUTCOME_FAILURE,
                        f"Response parsing/validation failed: {type(parse_exc).__name__}",
                        attempt=index,
                        tier=request.tier.value,
                        classification="validation",
                    )
                    return outcome

            outcome = CompatOutcome(
                status=OutcomeStatus.SUCCESS,
                model=plan.model,
                value=value,
                response=response,
                attempts=attempts,
                degraded=is_fallback or degraded,
                degradation_classification=degradation_cls,
                classification=terminal_cls,
                plan=plan,
            )
            self._emit(
                CompatEventType.OUTCOME_SUCCESS,
                f"Compatibility run succeeded via {request.tier.value}"
                + (" (degraded)" if outcome.degraded else ""),
                attempt=index,
                tier=request.tier.value,
                degraded=outcome.degraded,
                attempts=len(attempts),
            )
            return outcome

        # Exhausted the (at most two) attempts without success.
        outcome = CompatOutcome(
            status=OutcomeStatus.FAILED,
            model=plan.model,
            attempts=attempts,
            degraded=degraded,
            degradation_classification=degradation_cls,
            error=terminal_error,
            classification=terminal_cls,
            plan=plan,
        )
        self._emit(
            CompatEventType.OUTCOME_FAILURE,
            f"Compatibility run failed after {len(attempts)} attempt(s): "
            f"{terminal_cls.kind.value if terminal_cls else 'unknown'}",
            attempts=len(attempts),
            degraded=degraded,
            classification=terminal_cls.kind.value if terminal_cls else None,
        )
        return outcome

    async def aclose(self) -> ReleaseResult:
        """Async counterpart of :meth:`close` (no async resources to await)."""

        return self.close()

    async def __aenter__(self) -> AsyncCapabilityRunner:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# Descriptive aliases.
CompatExecutor = CapabilityRunner
CapabilityFallbackRunner = CapabilityRunner
AsyncCompatExecutor = AsyncCapabilityRunner


def run_compatible(
    response_model: type[BaseModel],
    messages: Sequence[dict[str, Any]],
    sender: Sender,
    *,
    provider: Any = "openai",
    mode: Any = None,
    listeners: Sequence[CompatListener] = (),
    **kwargs: Any,
) -> CompatOutcome:
    """Run a compatibility plan with a transient, always-released runner."""

    runner = CapabilityRunner(listeners=listeners)
    try:
        return runner.run(
            response_model, messages, sender, provider=provider, mode=mode, **kwargs
        )
    finally:
        runner.close()


async def arun_compatible(
    response_model: type[BaseModel],
    messages: Sequence[dict[str, Any]],
    sender: AsyncSender,
    *,
    provider: Any = "openai",
    mode: Any = None,
    listeners: Sequence[CompatListener] = (),
    **kwargs: Any,
) -> CompatOutcome:
    """Async counterpart of :func:`run_compatible`."""

    runner = AsyncCapabilityRunner(listeners=listeners)
    try:
        return await runner.run(
            response_model, messages, sender, provider=provider, mode=mode, **kwargs
        )
    finally:
        runner.close()


# Descriptive aliases for callers that prefer the task's vocabulary
# ---------------------------------------------------------------------------

ProviderCapabilities = CapabilityProfile
ProviderCapability = CapabilityProfile
CapabilityRegistry = CapabilityProbe
ProviderCapabilityMatrix = MappingProxyType(_PROVIDER_CAPABILITY_PROFILES)
detect_capabilities = probe_capabilities
inspect_capabilities = probe_capabilities
negotiate_provider_capabilities = probe_capabilities
get_provider_capabilities = get_capability_profile
CapabilityExecutor = CapabilityRunner
AsyncCompatRunner = AsyncCapabilityRunner
AsyncCapabilityExecutor = AsyncCapabilityRunner
FallbackExecutor = CapabilityRunner
SchemaFallbackRunner = CapabilityRunner
build_schema_compat_request = build_compatible_request
build_minimal_request = build_compatible_request
degrade_request = build_compat_plan
plan_schema_downgrade = build_compat_plan
classify_provider_rejection = classify_rejection
execute_with_schema_fallback = run_compatible
aexecute_with_schema_fallback = arun_compatible
